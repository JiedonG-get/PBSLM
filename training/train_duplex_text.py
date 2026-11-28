"""Pretrain PBSLM's native causal model on matched bilingual text partitions."""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from evaluation.provenance import capture
from models.duplex_lm import DuplexConfig, DuplexLM, file_sha256, load_checkpoint, save_checkpoint
from models.parallel_stream import StreamConfig, StreamModel
from runtime.duplex_tokens import DuplexTokenizer


SOURCES = (
    "training/train_duplex_text.py", "models/duplex_lm.py", "runtime/duplex_tokens.py",
    "scripts/data/prepare_duplex_text.py",
)


class TextBatches:
    def __init__(self, directory):
        path = directory / "manifest.json"
        self.manifest = json.loads(path.read_bytes())
        self.digest = file_sha256(path)
        if self.manifest["format"] != "pbslm.duplex_text.v1":
            raise ValueError("unsupported native corpus manifest")
        self.tokenizer_path = directory / "tokenizer.json"
        if file_sha256(self.tokenizer_path) != self.manifest["tokenizer_sha256"]:
            raise ValueError("corpus tokenizer checksum mismatch")
        self.vocab = DuplexTokenizer.load(self.tokenizer_path).vocab_size
        if self.vocab != self.manifest["vocabulary"]:
            raise ValueError("corpus vocabulary size mismatch")
        self.partitions = {}
        for entry in self.manifest["partitions"]:
            split = (entry["language"], entry["split"])
            partition = directory / entry["file"]
            if file_sha256(partition) != entry["sha256"]:
                raise ValueError(f"corpus partition checksum mismatch for {partition}")
            ids = np.memmap(partition, mode="r", dtype="<u2")
            if ids.size != entry["tokens"] or ids.max() >= self.vocab or split in self.partitions:
                raise ValueError(f"invalid corpus partition {partition}")
            self.partitions[split] = ids

    def draws(self, language, split, *, length, count, generator):
        ids = self.partitions[(language, split)]
        starts = torch.randint(0, len(ids) - length, (count,), generator=generator).numpy()
        offsets = np.arange(length + 1)
        return torch.from_numpy(ids[starts[:, None] + offsets].astype(np.int64))


def loss(model, batch, device, *, mixed):
    tokens = batch.to(device, non_blocking=True)
    with torch.autocast(device, dtype=torch.float16, enabled=mixed):
        if isinstance(model, StreamModel):
            logits, _ = model.language(tokens[:, :-1])
        else:
            hidden, _ = model.encode(tokens[:, :-1])
            logits = model.logits(hidden)
        return F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].reshape(-1))


@torch.inference_mode()
def evaluate(model, batches, split, args, device):
    model.eval()
    generator = torch.Generator().manual_seed(16081)
    result = {}
    for language in ("en", "zh"):
        values = [float(loss(model, batches.draws(
            language, split, length=model.config.window, count=args.batch, generator=generator,
        ), device, mixed=device == "cuda")) for _ in range(args.eval_batches)]
        average = sum(values) / len(values)
        result[language] = {"token_loss": average, "perplexity": math.exp(average),
                            "tokens": args.eval_batches * args.batch * model.config.window}
    model.train()
    return result


def write_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--architecture", choices=("duplex", "parallel"), default="duplex")
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--length", type=int, default=192)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--minimum-seconds", type=float, default=0)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-batches", type=int, default=6)
    parser.add_argument("--report-every", type=int, default=50)
    parser.add_argument("--snapshot", nargs="*", type=int, default=[100, 500, 2500])
    parser.add_argument("--lr", type=float, default=0.00045)
    parser.add_argument("--seed", type=int, default=764)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.batch < 2 or args.batch % 2 or min(args.steps, args.report_every, args.eval_every, args.eval_batches) < 1:
        parser.error("use a positive even batch size and positive step/measurement counts")
    if not math.isfinite(args.minimum_seconds) or args.minimum_seconds < 0 or not 0 < args.lr < 1:
        parser.error("invalid training duration or learning rate")

    torch.manual_seed(args.seed)
    batches = TextBatches(args.corpus)
    if args.architecture == "parallel":
        model_type = StreamModel
        cfg = StreamConfig(batches.vocab, width=args.width, depth=args.depth, window=args.length)
    else:
        model_type = DuplexLM
        cfg = DuplexConfig(batches.vocab, args.width, args.depth, args.heads, args.length)
    mixed = args.device == "cuda"
    if mixed:
        torch.backends.cuda.matmul.allow_tf32 = True
    settings = {"text_manifest_sha256": batches.digest, "batch": args.batch, "seed": args.seed,
                "lr": args.lr, "precision": "amp-fp16" if mixed else "float32"}
    progress = {"step": 0, "train_tokens": 0, "training_seconds": 0.0, "scaler": None}
    latest = args.output / "checkpoint.pt"
    if args.resume:
        model, checkpoint = load_checkpoint(latest, batches.tokenizer_path)
        if cfg != model.config or checkpoint["stage"] != "text" or checkpoint["settings"] != settings:
            raise ValueError("resume checkpoint configuration differs from the requested run")
        progress = checkpoint["progress"]
    else:
        args.output.mkdir(parents=True)
        model = model_type(cfg)
    model.to(args.device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=mixed)
    scaler = torch.amp.GradScaler(args.device, enabled=mixed)
    generator = torch.Generator().manual_seed(args.seed + 1)
    if args.resume:
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(progress["scaler"])
        generator.set_state(checkpoint["rng"])
        del checkpoint
    params = sum(parameter.numel() for parameter in model.parameters())
    run = {
        "format": "pbslm.duplex_text.train.v1", "architecture": asdict(cfg), "parameters": params,
        "initialization": "random", "settings": settings,
        "corpus": batches.manifest,
        "provenance": capture((*SOURCES, "models/parallel_stream.py") if args.architecture == "parallel" else SOURCES),
        "requested_steps": args.steps,
        "requested_minimum_seconds": args.minimum_seconds,
    }
    write_json(args.output / "run.json", run)
    args.output.joinpath("tokenizer.json").write_bytes(batches.tokenizer_path.read_bytes())
    step = progress["step"]
    prior_seconds = progress["training_seconds"]
    start = perf_counter()
    session_tokens = 0
    accumulated_loss = 0.0
    measurements = 0
    print(f"Training {params:,} native parameters on {args.device} from step {step}", flush=True)

    def elapsed():
        return prior_seconds + perf_counter() - start

    with (args.output / "metrics.jsonl").open("a", encoding="utf-8", buffering=1) as records:
        while step < args.steps or elapsed() < args.minimum_seconds:
            step += 1
            # A short warmup and a plateau keep resumed or extended runs comparable.
            optimizer.param_groups[0]["lr"] = args.lr * min(1.0, step / 150)
            batch = torch.cat([
                batches.draws(language, "train", length=cfg.window, count=args.batch // 2, generator=generator)
                for language in ("en", "zh")
            ])
            optimizer.zero_grad(set_to_none=True)
            batch_loss = loss(model, batch, args.device, mixed=mixed)
            if not torch.isfinite(batch_loss):
                raise FloatingPointError("nonfinite native training loss")
            scaler.scale(batch_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            session_tokens += args.batch * cfg.window
            accumulated_loss += float(batch_loss)
            measurements += 1
            validate = step == 1 or step % args.eval_every == 0 or step in args.snapshot
            finished = step >= args.steps and elapsed() >= args.minimum_seconds
            if step % args.report_every == 0 or validate or finished:
                entry = {"step": step, "train_tokens": progress["train_tokens"] + session_tokens,
                         "training_seconds": elapsed(), "train_loss": accumulated_loss / measurements,
                         "session_tokens_per_second": session_tokens / (perf_counter() - start)}
                if validate or finished:
                    entry["validation"] = evaluate(model, batches, "validation", args, args.device)
                if mixed:
                    entry["peak_cuda_bytes"] = torch.cuda.max_memory_allocated()
                records.write(json.dumps(entry, allow_nan=False) + "\n")
                print(json.dumps(entry, allow_nan=False), flush=True)
                write_json(args.output / "status.json", {**entry, "phase": "running"})
                accumulated_loss = 0.0
                measurements = 0
            if validate or finished:
                saved = {"step": step, "train_tokens": progress["train_tokens"] + session_tokens,
                         "training_seconds": elapsed(), "scaler": scaler.state_dict()}
                save_checkpoint(latest, model, tokenizer_sha256=batches.manifest["tokenizer_sha256"],
                                stage="text", progress=saved, optimizer=optimizer, rng=generator, settings=settings)
                if step in args.snapshot:
                    snapshot = args.output / f"text-step-{step}.pt"
                    snapshot.hardlink_to(latest)
        summary = {
            **run, "step": step, "train_tokens": progress["train_tokens"] + session_tokens,
            "training_seconds": elapsed(), "test": evaluate(model, batches, "test", args, args.device),
            "checkpoint_sha256": file_sha256(latest), "phase": "finished",
        }
        write_json(args.output / "summary.json", summary)
        write_json(args.output / "status.json", summary)


if __name__ == "__main__":
    main()
