"""Train causal memory coordinates on natural English and Chinese text partitions."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from evaluation.provenance import capture
from models.duplex_lm import file_sha256, load_checkpoint
from models.online_language_memory import FORMAT, OnlineLanguageMemory
from training.train_duplex_text import TextBatches, write_json


@torch.inference_mode()
def evaluate(model, corpus, split, args):
    model.eval()
    generator = torch.Generator().manual_seed(726711)
    report = {}
    for language in ("en", "zh"):
        pairs = []
        for _ in range(args.eval_batches):
            batch = corpus.draws(language, split, length=args.length, count=args.batch,
                                 generator=generator).to(args.device)
            scores = {}
            for mode in ("off", "normal", "shuffled", "int8"):
                prediction, _ = model(batch[:, :-1], mode="normal" if mode == "int8" else mode,
                                      quantized=mode == "int8")
                losses = F.cross_entropy(prediction.flatten(0, 1), batch[:, 1:].reshape(-1), reduction="none")
                scores[mode] = float(losses.mean())
            pairs.append(scores)
        report[language] = {name: sum(row[name] for row in pairs) / len(pairs) for name in pairs[0]}
        report[language]["normal_minus_off"] = report[language]["normal"] - report[language]["off"]
        report[language]["tokens"] = args.eval_batches * args.batch * args.length
    model.train()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--memory-width", type=int, default=32)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--seed", type=int, default=89111)
    args = parser.parse_args()
    if min(args.steps, args.batch, args.length, args.memory_width, args.eval_every, args.eval_batches) < 1 or args.batch % 2:
        parser.error("positive sizes and an even batch are required")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed + 1)
    corpus = TextBatches(args.corpus)
    backbone, checkpoint = load_checkpoint(args.base, corpus.tokenizer_path)
    model = OnlineLanguageMemory(backbone, key_width=args.memory_width, value_width=args.memory_width).to(args.device)
    optimizer = torch.optim.AdamW(model.memory_parameters(), lr=args.lr)
    settings = {"base_sha256": file_sha256(args.base), "corpus_manifest_sha256": corpus.digest,
                "base_step": checkpoint["progress"]["step"], "seed": args.seed, "steps": args.steps,
                "batch": args.batch, "length": args.length, "memory_width": args.memory_width,
                "total_parameters": sum(p.numel() for p in model.parameters()),
                "trainable_parameters": sum(p.numel() for p in model.memory_parameters()),
                "provenance": capture(("training/train_online_language_memory.py", "models/online_language_memory.py",
                                        "models/parallel_stream.py", "training/train_duplex_text.py"))}
    write_json(args.output / "run.json", settings)
    best = float("inf")
    started = perf_counter()
    for step in range(1, args.steps + 1):
        tokens = torch.cat([corpus.draws(language, "train", length=args.length, count=args.batch // 2,
                                        generator=generator) for language in ("en", "zh")]).to(args.device)
        prediction, _ = model(tokens[:, :-1])
        loss = F.cross_entropy(prediction.flatten(0, 1), tokens[:, 1:].reshape(-1))
        if not torch.isfinite(loss):
            raise FloatingPointError("online language loss is nonfinite")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.memory_parameters(), 1.)
        optimizer.step()
        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            validation = evaluate(model, corpus, "validation", args)
            objective = sum(row["normal"] for row in validation.values())
            if objective < best:
                best = objective
                torch.save({"format": FORMAT, "memory": model.memory_state_dict(), "step": step,
                            "settings": settings, "validation": validation}, args.output / "best.tmp")
                (args.output / "best.tmp").replace(args.output / "best.pt")
            row = {"step": step, "seconds": perf_counter() - started, "train_loss": float(loss.detach()),
                   "validation": validation,
                   "peak_cuda_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else 0}
            with (args.output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")
            write_json(args.output / "status.json", {"phase": "running", **row})
            print(row, flush=True)
    selected = torch.load(args.output / "best.pt", map_location=args.device, weights_only=True)
    model.load_state_dict(selected["memory"], strict=False)
    report = {"phase": "finished", "selected_step": selected["step"], "seconds": perf_counter() - started,
              "settings": settings, "test": evaluate(model, corpus, "test", args),
              "checkpoint_bytes": (args.output / "best.pt").stat().st_size,
              "checkpoint_sha256": file_sha256(args.output / "best.pt")}
    write_json(args.output / "report.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
