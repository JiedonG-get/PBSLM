"""Train a byte address reader with an auditable effective-runtime minimum."""

import argparse
from datetime import datetime, timezone
from functools import partial
import json
import math
from pathlib import Path
import random
from time import perf_counter

import torch

from evaluation.coded_queries import encode, queries
from evaluation.provenance import capture
from models.address_reader import AddressReader, FORMAT
from models.duplex_lm import file_sha256
from training.train_duplex_text import write_json


SOURCES = ("models/address_reader.py", "training/train_address_reader.py", "evaluation/coded_queries.py")


def now():
    return datetime.now(timezone.utc).isoformat()


@torch.inference_mode()
def evaluate(model, examples, batch):
    model.eval()
    good = 0
    accepted = 0
    mistakes = 0
    for start in range(0, len(examples), batch):
        part = examples[start:start + batch]
        addresses = model.read([item.text for item in part])
        for expected, actual in zip(part, addresses, strict=True):
            correct = (actual.key if actual else None) == expected.address
            good += correct
            accepted += actual is not None
            mistakes += actual is not None and not correct
    model.train()
    return {"questions": len(examples), "correct": good, "accepted": accepted, "accepted_errors": mistakes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--minimum-seconds", type=float, default=0.)
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--embedding", type=int, default=32)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--seed", type=int, default=81173)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--report-every", type=int, default=100)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--attribute-spans", action="store_true")
    parser.add_argument("--local-spans", action="store_true")
    parser.add_argument("--address-kind", choices=("coded", "graph"), default="coded")
    parser.add_argument("--graph-language-augmentation", action="store_true")
    parser.add_argument("--coded-language-augmentation", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.batch, args.width, args.embedding, args.eval_every, args.report_every) < 1:
        parser.error("training dimensions and intervals must be positive")
    if not math.isfinite(args.minimum_seconds) or args.minimum_seconds < 0 or not 0 < args.lr < 1:
        parser.error("invalid duration or learning rate")
    if args.graph_language_augmentation and args.address_kind != "graph":
        parser.error("language augmentation requires the graph address reader")
    if args.coded_language_augmentation and args.address_kind != "coded":
        parser.error("coded language augmentation requires the coded address reader")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    if args.address_kind == "graph":
        from evaluation.graph_queries import queries as query_generator
        query_generator = partial(query_generator, augmented=args.graph_language_augmentation)
    else:
        query_generator = partial(queries, augmented=args.coded_language_augmentation)
    config = {"embedding": args.embedding, "width": args.width}
    if args.attribute_spans:
        config["attribute_spans"] = True
    if args.local_spans:
        config["local_spans"] = True
    if args.address_kind == "graph":
        config["address_kind"] = "graph"
    settings = {"seed": args.seed, "batch": args.batch, "lr": args.lr, "config": config}
    if args.graph_language_augmentation:
        settings["graph_language_augmentation"] = True
    if args.coded_language_augmentation:
        settings["coded_language_augmentation"] = True
    model = AddressReader(**config).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    generator = random.Random(args.seed + 1)
    prior_seconds = 0.
    step = 0
    best_score = (-1, -1)
    if args.resume:
        saved = torch.load(args.output / "latest.pt", map_location=args.device, weights_only=False)
        if saved["settings"] != settings or saved["format"] != FORMAT:
            raise ValueError("resume settings differ from the saved experiment")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        generator.setstate(saved["random_state"])
        torch.set_rng_state(saved["torch_rng"].cpu())
        if args.device == "cuda" and saved.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(saved["cuda_rng"].cpu())
        step, prior_seconds = saved["step"], saved["effective_seconds"]
        best_score = tuple(saved["best_score"])
    else:
        args.output.mkdir(parents=True, exist_ok=False)
    validation = query_generator(710311, "validation", 2048)
    run = {"format": FORMAT, "started_utc": now(), "settings": settings,
           "minimum_seconds": args.minimum_seconds, "minimum_steps": args.steps,
           "parameters": sum(item.numel() for item in model.parameters()),
           "initial_effective_seconds": prior_seconds,
           "provenance": capture((*SOURCES, "evaluation/graph_queries.py") if args.address_kind == "graph" else SOURCES)}
    write_json(args.output / ("resume.json" if args.resume else "run.json"), run)
    start = perf_counter()
    effective_seconds = prior_seconds
    seen_bytes = 0
    losses = []
    model.train()
    with (args.output / "metrics.jsonl").open("a", encoding="utf-8", buffering=1) as metrics:
        while step < args.steps or effective_seconds < args.minimum_seconds:
            began = perf_counter()
            step += 1
            examples = query_generator(generator.getrandbits(63), "train", args.batch)
            tokens, lengths, roles, attributes = encode(examples, attribute_spans=args.attribute_spans,
                                                        address_kind=args.address_kind)
            tokens, roles, attributes = (item.to(args.device) for item in (tokens, roles, attributes))
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(tokens, lengths, roles, attributes)
            if not torch.isfinite(loss):
                raise FloatingPointError("address learning produced a nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            losses.append(float(loss.detach()))
            seen_bytes += int(lengths.sum())
            if args.device == "cuda":
                torch.cuda.synchronize()
            effective_seconds += perf_counter() - began
            finished = step >= args.steps and effective_seconds >= args.minimum_seconds
            validate = step == 1 or step % args.eval_every == 0 or finished
            if step % args.report_every == 0 or validate or finished:
                entry = {"step": step, "effective_seconds": effective_seconds,
                         "session_wall_seconds": perf_counter() - start, "utc": now(),
                         "train_loss": sum(losses) / len(losses), "session_bytes": seen_bytes}
                if validate:
                    entry["validation"] = evaluate(model, validation, args.batch)
                    score = (entry["validation"]["correct"], -entry["validation"]["accepted_errors"])
                    if score > best_score:
                        best_score = score
                        best = {"format": FORMAT, "config": config, "model": model.state_dict(),
                                "step": step, "effective_seconds": effective_seconds, "validation": entry["validation"]}
                        torch.save(best, args.output / "best.tmp")
                        (args.output / "best.tmp").replace(args.output / "best.pt")
                entry["best_score"] = best_score
                if args.device == "cuda":
                    entry["peak_cuda_bytes"] = torch.cuda.max_memory_allocated()
                metrics.write(json.dumps(entry, allow_nan=False) + "\n")
                write_json(args.output / "status.json", {**entry, "phase": "finished" if finished else "running"})
                print(json.dumps(entry, allow_nan=False), flush=True)
                losses.clear()
            if validate:
                saved = {"format": FORMAT, "settings": settings, "config": config,
                         "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                         "step": step, "effective_seconds": effective_seconds,
                         "best_score": best_score, "random_state": generator.getstate(),
                         "torch_rng": torch.get_rng_state(),
                         "cuda_rng": torch.cuda.get_rng_state() if args.device == "cuda" else None}
                torch.save(saved, args.output / "latest.tmp")
                (args.output / "latest.tmp").replace(args.output / "latest.pt")
        report = {"phase": "finished", "step": step, "effective_seconds": effective_seconds,
                  "session_wall_seconds": perf_counter() - start, "finished_utc": now(),
                  "minimum_seconds": args.minimum_seconds, "best_sha256": file_sha256(args.output / "best.pt"),
                  "latest_sha256": file_sha256(args.output / "latest.pt"), "provenance": run["provenance"]}
        write_json(args.output / "report.json", report)


if __name__ == "__main__":
    main()
