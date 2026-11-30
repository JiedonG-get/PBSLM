"""Train the adaptive memory codec with bounded storage and resumable timing."""

import argparse
import json
from math import log
from pathlib import Path
from shutil import disk_usage
from time import perf_counter

import numpy as np
import torch

from evaluation.provenance import capture
from models.adaptive_memory_codec import AdaptiveMemoryCodec
from models.file_hash import file_sha256
from training.train_duplex_text import write_json


def save(path, payload):
    pending = path.with_suffix(".pending")
    torch.save(payload, pending)
    pending.replace(path)


def load_checkpoint(path):
    # Initial runs saved the validation score as a NumPy scalar.
    numpy_scalar = np._core.multiarray.scalar
    with torch.serialization.safe_globals([numpy_scalar, np.dtype, type(np.dtype("float64"))]):
        return torch.load(path, map_location="cpu", weights_only=True)


def inference(model, values, weight_bits):
    if weight_bits is None:
        return model(values)
    limit = (1 << (weight_bits - 1)) - 1
    weights = {}
    for name, parameter in model.named_parameters():
        if parameter.ndim == 2:
            scale = (parameter.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / limit)
            quantized = (parameter.detach() / scale).round().clamp(-limit, limit)
            reconstructed = quantized * scale.half().float()
        else:
            reconstructed = parameter.detach().half().float()
        weights[name] = parameter + (reconstructed - parameter).detach()
    return torch.func.functional_call(model, weights, (values,))


def validate(model, arrays, device, weight_bits):
    results = {}
    with torch.no_grad():
        for name, rows in arrays.items():
            total = 0.
            for part in rows.split(64):
                part = part.to(device)
                total -= float(inference(model, part, weight_bits).gather(-1, part[..., None]).sum())
            results[name] = total / rows.numel() / log(2.)
    return results


def train(args):
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = False
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "report.json").exists():
        raise ValueError("run is already finished")
    if disk_usage(args.output).free < 10 * (1 << 30):
        raise RuntimeError("codec training reached the disk headroom reserve")
    with np.load(args.data) as inputs:
        train_rows = torch.from_numpy(inputs["train_values"].copy()).long()
        validation = torch.from_numpy(inputs["validation_values"].copy()).long()
        labels = inputs["validation_families"]
        valid_rows = {str(family): validation[np.flatnonzero(labels == family)[:192]] for family in np.unique(labels)}
    settings = {"model": {"width": args.width, "history": args.history, "use_memory": not args.plain},
                "data_sha256": file_sha256(args.data), "seed": args.seed,
                "batch_size": args.batch_size, "device": args.device, "learning_rate": args.learning_rate,
                "source_sha256": file_sha256(Path("models/adaptive_memory_codec.py"))}
    if args.train_weight_bits is not None:
        settings["train_weight_bits"] = args.train_weight_bits
    train_rows = train_rows.to(device)
    model = AdaptiveMemoryCodec(**settings["model"]).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=.02)
    rng = torch.Generator().manual_seed(args.seed + 1)
    latest = args.output / "latest.pt"
    best = args.output / "best.pt"
    steps, elapsed, best_score = 0, 0., float("inf")
    if latest.is_file():
        prior = load_checkpoint(latest)
        if prior["settings"] != settings:
            raise ValueError("checkpoint settings differ from this run")
        model.load_state_dict(prior["model"])
        optim.load_state_dict(prior["optimizer"])
        rng.set_state(prior["rng"])
        steps, elapsed, best_score = prior["steps"], prior["seconds"], prior["best_score"]
    began = perf_counter()
    parameters = sum(item.numel() for item in model.parameters())
    while True:
        ids = torch.randint(len(train_rows), (args.batch_size,), generator=rng)
        values = train_rows[ids.to(device)]
        loss = -inference(model, values, args.train_weight_bits).gather(-1, values[..., None]).mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optim.step()
        steps += 1
        seconds = elapsed + perf_counter() - began
        done = (args.seconds and seconds >= args.seconds) or (args.steps and steps >= args.steps)
        if steps == 1 or steps % args.checkpoint_every == 0 or done:
            scores = validate(model, valid_rows, device, args.train_weight_bits)
            score = float(np.mean(tuple(scores.values())))
            improved = score < best_score
            best_score = min(score, best_score)
            snapshot = {"model": model.state_dict(), "settings": settings, "steps": steps, "seconds": seconds,
                        "parameters": parameters, "validation_bits_per_value": scores, "best_score": best_score}
            if improved:
                save(best, snapshot)
            save(latest, {**snapshot, "optimizer": optim.state_dict(), "rng": rng.get_state()})
            row = {"steps": steps, "effective_seconds": seconds, "training_loss": float(loss.detach()),
                   "validation_bits_per_value": scores, "best_validation_mean": best_score,
                   "peak_cuda_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
                   "disk_free_bytes": disk_usage(args.output).free}
            with (args.output / "metrics.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
            if row["disk_free_bytes"] < 10 * (1 << 30):
                raise RuntimeError("codec training reached the disk headroom reserve")
        if done:
            break
    write_json(args.output / "report.json", {"phase": "finished", "settings": settings, "parameters": parameters,
               "steps": steps, "effective_seconds": seconds, "best_sha256": file_sha256(best),
               "latest_sha256": file_sha256(latest), "metrics_sha256": file_sha256(args.output / "metrics.jsonl"),
               "provenance": capture(("models/adaptive_memory_codec.py", "training/train_adaptive_memory_codec.py"))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--seconds", type=int, default=0)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--checkpoint-every", type=int, default=2000)
    parser.add_argument("--width", type=int, default=80)
    parser.add_argument("--history", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--learning-rate", type=float, default=.001)
    parser.add_argument("--seed", type=int, default=413927)
    parser.add_argument("--train-weight-bits", type=int, choices=(4, 8))
    parser.add_argument("--plain", action="store_true")
    args = parser.parse_args()
    if min(args.seconds, args.steps) < 0 or not (args.seconds or args.steps):
        parser.error("set a positive training duration or step budget")
    if min(args.width, args.history, args.batch_size, args.checkpoint_every, args.learning_rate) <= 0:
        parser.error("training dimensions and learning rate must be positive")
    train(args)


if __name__ == "__main__":
    main()
