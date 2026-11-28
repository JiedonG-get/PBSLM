"""Compare continued text training with and without simulation of packed weights."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn.utils import parametrize

from evaluation.eval_packed_stream import FORMAT, restore
from evaluation.provenance import capture
from models.duplex_lm import file_sha256, load_checkpoint
from models.packed_weights import pack_modules, quantize_for_training, restore_master_weights
from models.parallel_stream import StreamModel
from training.train_duplex_text import TextBatches, evaluate, loss, write_json


def score_packed(model, path, corpus, args):
    model.to("cpu").half()
    pack_modules(model, bits=4, group_size=32, tile_rows=512)
    torch.save({
        "format": FORMAT, "config": asdict(model.config), "bits": 4, "group_size": 32, "tile_rows": 512,
        "state": model.state_dict(), "tokenizer_sha256": file_sha256(corpus.tokenizer_path),
    }, path)
    loaded = restore(path, corpus.tokenizer_path).to(args.device)
    result = evaluate(loaded, corpus, "test", args, args.device)
    return {"file_bytes": path.stat().st_size, "sha256": file_sha256(path), "test": result}


def adapt(args, corpus, folder, quantized):
    model, payload = load_checkpoint(args.checkpoint, corpus.tokenizer_path)
    if not isinstance(model, StreamModel) or payload["stage"] != "text":
        raise ValueError("use a native recurrent text checkpoint")
    if payload["settings"]["text_manifest_sha256"] != corpus.digest:
        raise ValueError("benchmark corpus does not match training source")
    del payload
    model.to(args.device).train()
    if quantized:
        quantize_for_training(model)
    cuda = args.device == "cuda"
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=cuda)
    scaler = torch.amp.GradScaler(args.device, enabled=cuda)
    generator = torch.Generator().manual_seed(args.seed)
    started = perf_counter()
    history = []
    with (folder / "training.jsonl").open("x", buffering=1) as log:
        for step in range(1, args.steps + 1):
            batch = torch.cat([corpus.draws(lang, "train", length=model.config.window,
                                           count=args.batch // 2, generator=generator)
                               for lang in ("en", "zh")])
            optimizer.zero_grad(set_to_none=True)
            with parametrize.cached():
                objective = loss(model, batch, args.device, mixed=cuda)
            if not torch.isfinite(objective):
                raise FloatingPointError("invalid loss")
            scaler.scale(objective).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            scaler.step(optimizer)
            scaler.update()
            if step == 1 or step % 100 == 0 or step == args.steps:
                item = {"step": step, "loss": float(objective), "seconds": perf_counter() - started}
                log.write(json.dumps(item) + "\n")
                print(quantized, item, flush=True)
                history.append(item)
    del optimizer, objective
    restore_master_weights(model)
    return {"quantized_during_training": quantized, "last_step": history[-1],
            "packed": score_packed(model, folder / "packed.pt", corpus, args)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument("--seed", type=int, default=8330)
    parser.add_argument("--lr", type=float, default=.00015)
    args = parser.parse_args()
    if args.batch < 2 or args.batch % 2 or min(args.steps, args.eval_batches) < 1 or not 0 < args.lr < 1:
        parser.error("invalid paired training dimensions")
    corpus = TextBatches(args.corpus)
    args.output.mkdir(parents=True)
    original, _ = load_checkpoint(args.checkpoint, corpus.tokenizer_path)
    source = score_packed(original, args.output / "baseline-int4.pt", corpus, args)
    del original
    arms = {}
    for name, quantized in (("dense_training", False), ("quantized_training", True)):
        directory = args.output / name
        directory.mkdir()
        arms[name] = adapt(args, corpus, directory, quantized)
    report = {
        "format": "pbslm.packed_recovery.v1", "seed": args.seed, "base_sha256": file_sha256(args.checkpoint),
        "batch": args.batch, "steps": args.steps, "lr": args.lr, "original_packed": source, "arms": arms,
        "provenance": capture(("training/train_packed_recovery.py", "training/train_duplex_text.py",
                               "models/packed_weights.py", "models/parallel_stream.py",
                               "evaluation/eval_packed_stream.py")),
    }
    write_json(args.output / "report.json", report)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
