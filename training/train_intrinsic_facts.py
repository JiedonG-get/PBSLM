"""Store verifiable fact worlds in a small recurrent model and score refusal."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from evaluation.intrinsic_facts import ATTRIBUTES, CORPUS_FORMAT, UNKNOWN, VALUES, encode, world
from evaluation.intrinsic_metrics import calibrate, fixed_threshold_curve, measure
from evaluation.provenance import capture
from models.duplex_lm import file_sha256, load_checkpoint
from models.packed_weights import pack_modules
from models.parallel_stream import StreamConfig, StreamModel
from runtime.duplex_tokens import DuplexTokenizer
from training.train_duplex_text import write_json


SOURCES = (
    "training/train_intrinsic_facts.py", "models/parallel_stream.py", "models/packed_weights.py",
    "evaluation/intrinsic_facts.py", "evaluation/intrinsic_metrics.py",
)


class ClosedBook(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.answer = nn.Linear(backbone.config.width, VALUES + 1)

    def features(self, tokens, last):
        hidden, _ = self.backbone.encode(self.backbone.tokens(tokens))
        return hidden[torch.arange(len(tokens), device=tokens.device), last]

    def forward(self, tokens, last):
        return self.answer(self.features(tokens, last))


class FactorizedBook(ClosedBook):
    """Resolve identity and property, then read the corresponding learned weight row."""

    def __init__(self, backbone, sites):
        super().__init__(backbone)
        self.sites = sites
        width = backbone.config.width
        self.site_head = nn.Linear(width, sites + 1)
        self.property_head = nn.Linear(width, len(ATTRIBUTES))
        self.facts = nn.Embedding(sites * len(ATTRIBUTES), VALUES)
        self.known = nn.Linear(width, 1)

    def _scores(self, features, site, prop):
        route = site * len(ATTRIBUTES) + prop
        values = self.answer(features)
        logits = values[..., :VALUES] + self.facts(route)
        gate = self.known(features).float()
        # Marginalize the model's learned known/unknown decision.
        values = logits.float().log_softmax(-1) + F.logsigmoid(gate)
        return torch.cat((values, F.logsigmoid(-gate)), dim=-1)

    def forward(self, tokens, last):
        features = self.features(tokens, last)
        entities = self.site_head(features)
        properties = self.property_head(features)
        entity = entities.argmax(-1)
        scores = self._scores(features, entity.clamp_max(self.sites - 1), properties.argmax(-1))
        scores[entity == self.sites, UNKNOWN] = 0
        return scores

    def loss(self, examples, rows):
        features = self.features(examples.tokens[rows], examples.last[rows])
        site = examples.sites[rows]
        prop = examples.properties[rows]
        scores = self._scores(features, site.clamp_min(0), prop)
        entity = torch.where(site >= 0, site, self.sites)
        identification = F.cross_entropy(self.site_head(features), entity)
        relation = F.cross_entropy(self.property_head(features), prop)
        return F.nll_loss(scores, examples.answers[rows]) + identification + .6 * relation


class SpanBook(FactorizedBook):
    """Pool learned identity, region and property spans before reading fact weights."""

    def __init__(self, backbone, sites):
        super().__init__(backbone, sites)
        width = backbone.config.width
        self.roles = nn.Linear(width, 4)
        self.address = nn.Linear(width * 2, width)
        self.fusion = nn.Linear(width * 3, width)

    def _read(self, tokens, last):
        hidden, _ = self.backbone.encode(self.backbone.tokens(tokens))
        roles = self.roles(hidden)
        mask = torch.arange(tokens.size(-1), device=tokens.device)[None] <= last[:, None]
        weights = roles[..., 1:].float().masked_fill(~mask[..., None], float("-inf")).softmax(dim=1)
        summaries = (weights.transpose(1, 2).to(hidden.dtype) @ hidden)
        identity, region, relation = summaries.unbind(dim=1)
        destination = self.address(torch.cat((identity, region), dim=-1)).tanh()
        features = self.fusion(summaries.flatten(1)).tanh()
        return features, self.site_head(destination), self.property_head(relation), roles

    def forward(self, tokens, last):
        features, entities, properties, _ = self._read(tokens, last)
        entity = entities.argmax(-1)
        scores = self._scores(features, entity.clamp_max(self.sites - 1), properties.argmax(-1))
        scores[entity == self.sites, UNKNOWN] = 0
        return scores

    def loss(self, examples, rows):
        features, entities, properties, roles = self._read(examples.tokens[rows], examples.last[rows])
        site, prop = examples.sites[rows], examples.properties[rows]
        scores = self._scores(features, site.clamp_min(0), prop)
        destination = torch.where(site >= 0, site, self.sites)
        return (F.nll_loss(scores, examples.answers[rows]) + F.cross_entropy(entities, destination)
                + .6 * F.cross_entropy(properties, prop)
                + F.cross_entropy(roles.flatten(0, 1), examples.roles[rows].flatten()))


class SpeechReplay:
    """Train and score speech with the same backbone that learns the facts."""

    def __init__(self, args, tokenizer, model):
        from evaluation.duplex_speech import DATASET_SHA256
        from evaluation.parallel_speech import AcousticEvents, canonical_outputs, load_codec, voice_examples
        from evaluation.parallel_stream_fixtures import vocabulary
        from models.duplex_acoustic import DuplexAcousticEncoder
        from training.train_duplex_acoustic import CLASSES
        from training.train_parallel_speech import tensor_dataset

        if file_sha256(args.speech) != DATASET_SHA256:
            raise ValueError("speech corpus checksum mismatch")
        self.codec = AcousticEvents(load_codec(args.codec, args.device))
        if model.config.audio_bins != self.codec.width or model.config.port_version != 2:
            raise ValueError("speech checkpoint and codec have incompatible ports")
        self.hashes = {
            "speech_sha256": DATASET_SHA256,
            "codec_sha256": file_sha256(args.codec),
            "scorer_sha256": file_sha256(args.scorer),
        }
        payload = torch.load(args.scorer, weights_only=True, map_location="cpu")
        if tuple(payload["classes"]) != CLASSES:
            raise ValueError("scorer label inventory mismatch")
        self.recognizer = DuplexAcousticEncoder(classes=len(CLASSES)).to(args.device).eval()
        self.recognizer.load_state_dict(payload["weights"])
        self.train, _ = voice_examples(args.speech, self.codec, "train", 140)
        test, _ = voice_examples(args.speech, self.codec, "test", 42)
        self.narrator = canonical_outputs(self.train)
        codes = vocabulary(tokenizer)
        self.symbols = (codes["signal"], codes["quiet"], tokenizer.encode("L")[0], tokenizer.encode("R")[0])
        self.test = tensor_dataset(test, self.narrator, model, self.symbols, 160, 98291, args.device,
                                   held_out=True)
        self.generator = torch.Generator().manual_seed(args.seed + 11)
        self.device = args.device

    def loss(self, model, count):
        from evaluation.parallel_speech import episodes
        from training.train_parallel_speech import objective

        batch, _, commands, _ = episodes(self.train, self.narrator, self.generator, count,
                                          model.config.image_side, self.symbols)
        feedback = (torch.rand(count, generator=self.generator) < .8).to(self.device)
        return objective(model, batch.to(self.device), feedback, commands=commands.to(self.device))

    def score(self, model):
        from training.train_parallel_speech import measure

        return measure(model, self.test, self.codec, self.narrator.to(self.device), self.recognizer)[0]


@torch.inference_mode()
def predict(model, examples, batch):
    return torch.cat([model(seq, last) for seq, last in zip(examples.tokens.split(batch), examples.last.split(batch),
                                                           strict=True)])


def export(path, model, args, bits, source_hash, speech_sources=None):
    torch.save({
        "format": CORPUS_FORMAT, "config": asdict(model.backbone.config),
        "bits": bits, "group_size": args.group_size, "tile_rows": args.tile_rows,
        "fact_sites": model.sites if isinstance(model, FactorizedBook) else None,
        "span_roles": isinstance(model, SpanBook),
        "speech_sources": speech_sources,
        "tokenizer_sha256": file_sha256(args.tokenizer), "source_checkpoint_sha256": source_hash,
        "model": model.state_dict(),
    }, path)
    return path.stat().st_size


def open_export(path, tokenizer, *, codec=None):
    payload = torch.load(path, weights_only=True, map_location="cpu")
    if payload["format"] != CORPUS_FORMAT or payload["tokenizer_sha256"] != file_sha256(tokenizer):
        raise ValueError("checkpoint format or tokenizer mismatch")
    if codec is not None and (payload.get("speech_sources") or {}).get("codec_sha256") != file_sha256(codec):
        raise ValueError("audio codec does not match deployment weights")
    backbone = StreamModel(StreamConfig(**payload["config"]))
    sites = payload.get("fact_sites")
    if payload.get("span_roles"):
        model = SpanBook(backbone, sites)
    else:
        model = FactorizedBook(backbone, sites) if sites else ClosedBook(backbone)
    if payload["bits"] == 16:
        model.half()
    if payload["bits"] < 16:
        pack_modules(model, bits=payload["bits"], group_size=payload["group_size"],
                     tile_rows=payload["tile_rows"], pack=False)
    model.load_state_dict(payload["model"])
    return model


def evaluate(model, validation, test, args):
    model.eval()
    device = args.device
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    val = predict(model, validation, args.eval_batch)
    output = predict(model, test, args.eval_batch)
    if device == "cuda":
        torch.cuda.synchronize()
    seconds = perf_counter() - started
    peak = torch.cuda.max_memory_allocated() if device == "cuda" else None
    threshold = calibrate(val, validation.answers, args.max_error)
    return {"validation": measure(val, validation, threshold, args.sites * 2),
            "test": measure(output, test, threshold, args.sites * 2),
            "test_fixed_threshold_curve": fixed_threshold_curve(output, test.answers),
            "peak_cuda_allocated_bytes": peak,
            "peak_scope": "includes resident model and input tensors in this process",
            "resident_tensor_bytes": sum(value.nbytes for value in model.state_dict().values()),
            "time_seconds": seconds}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=2817)
    parser.add_argument("--world-seed", type=int, default=1933)
    parser.add_argument("--sites", type=int, default=512)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--eval-batch", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--tile-rows", type=int, default=512)
    parser.add_argument("--max-error", type=float, default=.05)
    parser.add_argument("--diverse-prompts", action="store_true")
    parser.add_argument("--factorized", action="store_true")
    parser.add_argument("--span-roles", action="store_true")
    parser.add_argument("--speech", type=Path)
    parser.add_argument("--codec", type=Path)
    parser.add_argument("--scorer", type=Path)
    args = parser.parse_args()
    if min(args.steps, args.batch, args.eval_batch) < 1 or args.sites < 32 or not 0 <= args.max_error < 1:
        parser.error("use positive training sizes, at least 32 sites, and an error bound in [0, 1)")
    if args.span_roles and not args.factorized:
        parser.error("span roles require a factorized fact model")
    if any(path is not None for path in (args.speech, args.codec, args.scorer)) and not all(
        path is not None for path in (args.speech, args.codec, args.scorer, args.base)
    ):
        parser.error("joint speech training requires a base speech checkpoint, corpus, codec and scorer")
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed + 1)
    tokenizer = DuplexTokenizer.load(args.tokenizer)
    source_hash = None
    if args.base is not None:
        backbone, _ = load_checkpoint(args.base, args.tokenizer)
        if not isinstance(backbone, StreamModel):
            parser.error("expected an original PBSLM stream checkpoint")
        source_hash = file_sha256(args.base)
    else:
        backbone = StreamModel(StreamConfig(tokenizer.vocab_size, width=args.width, depth=args.depth))
    datasets = {split: encode(tokenizer, facts, split, diverse=args.diverse_prompts).to(args.device)
                for split, facts in world(args.world_seed, args.sites).items()}
    train = datasets["train"]
    if args.span_roles:
        model = SpanBook(backbone, args.sites)
    else:
        model = FactorizedBook(backbone, args.sites) if args.factorized else ClosedBook(backbone)
    model.to(args.device)
    replay = SpeechReplay(args, tokenizer, model.backbone) if args.speech is not None else None
    speech_before = replay.score(model.backbone.eval()) if replay is not None else None
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, fused=args.device == "cuda")
    args.output.mkdir(parents=True)
    started = perf_counter()
    with (args.output / "training.jsonl").open("x", buffering=1) as log:
        for step in range(1, args.steps + 1):
            index = torch.randint(len(train.answers), (args.batch,), generator=generator).to(args.device)
            if args.factorized:
                loss = model.loss(train, index)
            else:
                loss = F.cross_entropy(model(train.tokens[index], train.last[index]), train.answers[index])
            if replay is not None and step % 3 == 0:
                loss = loss + replay.loss(model.backbone, min(args.batch, 24))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            if step == 1 or step % 250 == 0 or step == args.steps:
                data = {"step": step, "loss": float(loss.detach()), "elapsed": perf_counter() - started}
                print(json.dumps(data), flush=True)
                log.write(json.dumps(data) + "\n")
                write_json(args.output / "status.json", {"phase": "running", **data})
    model.cpu().eval()
    del optimizer, loss
    torch.cuda.empty_cache() if args.device == "cuda" else None
    scores = {}
    path = args.output / "model-fp32.pt"
    speech_sources = replay.hashes if replay is not None else None
    export(path, model, args, 32, source_hash, speech_sources)
    for bits in (32, 16, 8, 4):
        if bits != 32:
            arm = open_export(path, args.tokenizer)
            if bits == 16:
                arm.half()
                dest = args.output / "model-fp16.pt"
            else:
                pack_modules(arm, bits=bits, group_size=args.group_size, tile_rows=args.tile_rows)
                dest = args.output / f"model-int{bits}.pt"
            export(dest, arm, args, bits, source_hash, speech_sources)
            del arm
        else:
            dest = path
        arm = open_export(dest, args.tokenizer).to(args.device)
        scores[str(bits)] = evaluate(arm, datasets["validate"], datasets["test"], args)
        scores[str(bits)]["file_bytes"] = dest.stat().st_size
        scores[str(bits)]["checkpoint_sha256"] = file_sha256(dest)
        bits_estimate = scores[str(bits)]["test"]["fano_bits_estimate"]
        scores[str(bits)]["estimated_fact_bits_per_file_byte"] = bits_estimate / dest.stat().st_size
        if replay is not None:
            scores[str(bits)]["speech_test"] = replay.score(arm.backbone)
        del arm
    report = {"phase": "finished", "world_seed": args.world_seed, "seed": args.seed, "sites": args.sites,
              "steps": args.steps, "base_sha256": source_hash, "diverse_prompts": args.diverse_prompts,
              "factorized": args.factorized, "span_roles": args.span_roles, "scores": scores,
              "provenance": capture(SOURCES if replay is None else (*SOURCES,
                                    "evaluation/parallel_speech.py", "training/train_parallel_speech.py",
                                    "models/parallel_audio_codec.py"))}
    if replay is not None:
        report["speech_before"] = speech_before
        report["speech_sources"] = replay.hashes
    write_json(args.output / "status.json", report)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
