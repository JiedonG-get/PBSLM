"""Train small learned storage models on the same frozen records."""

import argparse
import json
from pathlib import Path
from shutil import disk_usage
from time import perf_counter

import numpy as np
import torch

from evaluation.provenance import capture
from models.file_hash import file_sha256
from models.learned_storage import METHODS, build
from training.train_duplex_text import write_json


def archive(model, path, bank):
    quantized = {key: value.detach().cpu().numpy().astype("<f2") for key, value in model.state_dict().items()}
    if bank is not None:
        quantized["retrieval_bank"] = bank.cpu().numpy().astype(np.uint8)
    staged = path.with_suffix(".pending.npz")
    np.savez_compressed(staged, **quantized)
    staged.replace(path)


def train(method, training, testing, training_labels, validation_labels, bank, args):
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed)
    model = build(method, bank).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    history, best = [], float("inf")
    started = perf_counter()
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    path = args.output / f"{method}.npz"
    for step in range(1, args.steps + 1):
        ids = torch.randint(len(training), (args.batch_size,), generator=rng)
        loss = model.loss(training[ids], training_labels[ids])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == args.steps:
            with torch.no_grad():
                validation = float(model.loss(testing, validation_labels))
            if validation < best:
                best = validation
                archive(model, path, bank)
            record = {"step": step, "loss": float(loss.detach()), "validation_loss": validation}
            history.append(record)
            print(json.dumps({"method": method, **record}), flush=True)
    parameters = sum(p.numel() for p in model.parameters())
    return {"phase": "finished", "parameters": parameters, "history": history, "validation_best": best,
            "weights_bytes": path.stat().st_size, "weights_sha256": file_sha256(path),
            "train_peak_cuda_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else 0,
            "elapsed_seconds": perf_counter() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--methods", nargs="+", default=tuple(method for method in METHODS if method != "ttt"),
                        choices=tuple(method for method in METHODS if method != "ttt"))
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=236549)
    args = parser.parse_args()
    if min(args.steps, args.batch_size) < 1:
        parser.error("steps and batch size must be positive")
    args.output.mkdir(exist_ok=True, parents=True)
    if disk_usage(args.output).free < 10 * (1 << 30):
        raise RuntimeError("learned storage experiment reached the disk headroom reserve")
    torch.set_num_threads(2)
    with np.load(args.data) as data:
        training = torch.as_tensor(data["train_values"], device=args.device, dtype=torch.long)
        labels = torch.as_tensor(data["train_programs"], device=args.device, dtype=torch.long)
        generator = torch.Generator().manual_seed(args.seed + 1)
        validation_ids = torch.randperm(len(data["validation_values"]), generator=generator)[:256]
        validation = torch.as_tensor(data["validation_values"][validation_ids], device=args.device, dtype=torch.long)
        validation_labels = torch.as_tensor(data["validation_programs"][validation_ids], device=args.device, dtype=torch.long)
        bank = training[torch.randperm(len(training), generator=generator)[:256]]
    data_hash = file_sha256(args.data)
    for method in args.methods:
        receipt = args.output / f"{method}-training.json"
        if receipt.exists():
            previous = json.loads(receipt.read_bytes())
            if previous["data_sha256"] != data_hash or previous["steps"] != args.steps or previous["seed"] != args.seed:
                raise ValueError("existing training used different settings")
            continue
        result = train(method, training, validation, labels, validation_labels, bank if method == "retrieval" else None, args)
        write_json(receipt, {"method": method, "seed": args.seed, "steps": args.steps, "batch_size": args.batch_size,
                             "data_sha256": data_hash, "result": result,
                             "provenance": capture(("training/train_learned_storage.py", "models/learned_storage.py"))})


if __name__ == "__main__":
    main()
