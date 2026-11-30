"""Train a small context-and-definition ranker with within-lemma negatives."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import random
import resource
from time import perf_counter_ns

import torch
from transformers import AutoModel, AutoTokenizer

from evaluation.concept_inventory import DATASETS, FILES, choose, summarize, targets, wordnet
from evaluation.concept_prototypes import SEMCOR_HASH, collect_examples, sentence_digest
from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json, quantiles
from models.file_hash import file_sha256
from models.graph_relation_encoder import BGE_WEIGHTS


def mark(tokens, index):
    context = tokens[max(0, index - 40):index]
    after = tokens[index + 1:index + 41]
    return " ".join((*context, "[unused1]", tokens[index], "[unused2]", *after))


class GlossRanker(torch.nn.Module):
    def __init__(self, directory, device, train_layers):
        super().__init__()
        if file_sha256(directory / "model.safetensors") != BGE_WEIGHTS:
            raise ValueError("the ranker requires the pinned English BGE encoder")
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        self.encoder = AutoModel.from_pretrained(directory, local_files_only=True)
        self.scorer = torch.nn.Linear(self.encoder.config.hidden_size, 1)
        self.device = torch.device(device)
        self.encoder.requires_grad_(False)
        if train_layers:
            for layer in self.encoder.encoder.layer[-train_layers:]:
                layer.requires_grad_(True)
        self.to(device)

    def forward(self, contexts, glosses):
        batch = self.tokenizer(contexts, glosses, truncation=True, max_length=128, padding=True, return_tensors="pt")
        with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"):
            output = self.encoder(**batch.to(self.device)).last_hidden_state[:, 0, :]
            scores = self.scorer(output)
        return scores.float().squeeze(-1)

    @classmethod
    def restore(cls, directory, checkpoint, device):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["format"] != "pbslm.concept_gloss_ranker.v1" or state["encoder_sha256"] != BGE_WEIGHTS:
            raise ValueError("gloss ranker does not match the pinned encoder")
        model = cls(directory, device, state["train_layers"])
        expected = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
        if set(expected) != set(state["parameters"]):
            raise ValueError("the gloss ranker checkpoint has incomplete weights")
        with torch.no_grad():
            for name, tensor in expected.items():
                tensor.copy_(state["parameters"][name])
        return model.eval()


def training_pool(samples, dictionary, glosses):
    negatives = defaultdict(set)
    for options in dictionary.values():
        ids = {sense for _, _, sense in options}
        for sense in ids:
            negatives[sense].update(ids - {sense})
    controls = {sense: sorted(ids) for sense, ids in negatives.items() if sense in samples and ids}
    return [(mark(words, index), sense, controls[sense]) for sense in sorted(controls)
            for words, index in dict.fromkeys(samples[sense]) if sense in glosses]


def train(model, pool, glosses, *, steps, seed, output):
    rng = random.Random(seed)
    model.train()
    parameters = [item for item in model.parameters() if item.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=3e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=model.device.type == "cuda")
    recent = []
    for step in range(1, steps + 1):
        batch = rng.choices(pool, k=12)
        marked = [context for context, _, _ in batch]
        positive = [glosses[sense][1] for _, sense, _ in batch]
        negative = [glosses[rng.choice(wrong)][1] for _, _, wrong in batch]
        values = model(marked + marked, positive + negative)
        high, low = values.chunk(2)
        loss = torch.nn.functional.softplus(low - high).mean() + .15 * (
            torch.nn.functional.softplus(-high).mean() + torch.nn.functional.softplus(low).mean())
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(parameters, 1.)
        scaler.step(optimizer)
        scaler.update()
        recent.append(loss.item())
        if step % 100 == 0 or step == steps:
            print(step, "loss", round(sum(recent) / len(recent), 5), flush=True)
            atomic_json(output / "training-progress.json", {"completed_steps": step, "requested_steps": steps,
                        "recent_mean_loss": sum(recent) / len(recent)})
            recent.clear()
    return model.eval()


@torch.inference_mode()
def gloss_scores(model, data, dictionary, glosses):
    pending, contexts, descriptions = [], [], []
    scores = defaultdict(dict)
    timings = []
    for identifier, lemma, pos, words, index, _ in data:
        marked = mark(words, index)
        for _, _, sense in sorted(dictionary.get((lemma, pos), ())):
            pending.append((identifier, sense))
            contexts.append(marked)
            descriptions.append(glosses[sense][1])
            if len(pending) == 64:
                started = perf_counter_ns()
                values = model(contexts, descriptions).tolist()
                timings.append((perf_counter_ns() - started) // len(values))
                for (identifier_, sense_), score in zip(pending, values, strict=True):
                    scores[identifier_][sense_] = score
                pending.clear()
                contexts.clear()
                descriptions.clear()
    if pending:
        started = perf_counter_ns()
        values = model(contexts, descriptions).tolist()
        timings.append((perf_counter_ns() - started) // len(values))
        for (identifier, sense), score in zip(pending, values, strict=True):
            scores[identifier][sense] = score
    return scores, quantiles(timings)


def measure(model, data, dictionary, key_senses, glosses):
    scores, timings = gloss_scores(model, data, dictionary, glosses)
    predictions = []
    for identifier, lemma, pos, _, _, annotations in data:
        expected = {key_senses[key] for key in annotations if key in key_senses}
        methods = {}
        if options := scores.get(identifier):
            selected, margin = choose(options)
            first = min(dictionary[lemma, pos])[2]
            methods = {"context_gloss": {"sense": selected, "margin": margin, "correct": selected in expected},
                       "dictionary_order": {"sense": first, "margin": None, "correct": first in expected}}
        predictions.append({"id": identifier, "predictions": methods})
    return predictions, timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--train-layers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=774197)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.steps < 1 or not 0 <= args.train_layers <= 12:
        parser.error("provide positive steps and zero to twelve trainable encoder layers")
    files = {**FILES, "semcor.zip": SEMCOR_HASH}
    for name, digest in files.items():
        if file_sha256(args.inputs / name) != digest:
            raise ValueError(f"frozen input differs for {name}")
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    corpora = {name: targets(args.inputs, name) for name in DATASETS}
    entries = [entry for corpus in corpora.values() for entry in corpus]
    requested = {(row[1], row[2]) for row in entries}
    dictionary, sense_keys, glosses = wordnet(args.inputs / "wordnet-3.0.tar.gz", requested)
    samples, _, training_filter = collect_examples(args.inputs / "semcor.zip", set(dictionary), sense_keys,
                                                   exclude={sentence_digest(row[3]) for row in entries},
                                                   maximum=16, seed=args.seed)
    pool = training_pool(samples, dictionary, glosses)
    model = GlossRanker(args.encoder, args.device, args.train_layers)
    if model.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(model.device)
    train(model, pool, glosses, steps=args.steps, seed=args.seed, output=args.output)
    checkpoint = args.output / "trainable-parameters.pt"
    weights = {name: tensor.detach().cpu().half() for name, tensor in model.named_parameters() if tensor.requires_grad}
    torch.save({"format": "pbslm.concept_gloss_ranker.v1", "parameters": weights, "encoder_sha256": BGE_WEIGHTS,
                "train_layers": args.train_layers}, checkpoint)
    with torch.no_grad():
        for name, tensor in model.named_parameters():
            if name in weights:
                tensor.copy_(weights[name])
    reports, traces = {}, {}
    for name, data in corpora.items():
        rows, timing = measure(model, data, dictionary, sense_keys, glosses)
        traces[name] = rows
        reports[name] = {"context_gloss": summarize(rows, "context_gloss"),
                         "dictionary_order": summarize(rows, "dictionary_order"),
                         "selective": {cut: summarize(rows, "context_gloss", cut) for cut in (.1, .25, .5, 1., 2., 3.)},
                         "batched_latency_per_pair": timing}
        print(name, reports[name]["context_gloss"], flush=True)
    output = args.output / "predictions.json.gz"
    with gzip.GzipFile(filename=str(output), mode="wb", mtime=0) as stream:
        stream.write(json.dumps(traces, separators=(",", ":")).encode())
    atomic_json(args.output / "report.json", {"phase": "complete", "input_sha256": files, "results": reports,
                "steps": args.steps, "train_layers": args.train_layers, "seed": args.seed,
                "training_pool": len(pool), "training_filter": training_filter,
                "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
                "trainable_parameters": sum(tensor.numel() for tensor in weights.values()),
                "adaptation_bytes": checkpoint.stat().st_size, "adaptation_sha256": file_sha256(checkpoint),
                "predictions_sha256": file_sha256(output),
                "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                "peak_cuda_bytes": torch.cuda.max_memory_allocated(model.device) if model.device.type == "cuda" else 0,
                "provenance": capture(("evaluation/concept_gloss_ranker.py", "evaluation/concept_prototypes.py"))})


if __name__ == "__main__":
    main()
