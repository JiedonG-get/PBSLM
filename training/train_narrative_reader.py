"""Learn language operations and copied operands from training-only bAbI annotations."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from evaluation.narrative_data import OPERATIONS, annotate, dataset_sha256, stories, tokenize
from evaluation.provenance import capture
from models.duplex_lm import file_sha256
from models.narrative_reader import FORMAT, NarrativeReader
from training.train_duplex_text import write_json


SOURCES = ("training/train_narrative_reader.py", "evaluation/narrative_data.py", "models/narrative_reader.py")


@torch.inference_mode()
def evaluate(model, examples, *, batch):
    correct = 0
    accepted = 0
    for start in range(0, len(examples), batch):
        part = examples[start:start + batch]
        predictions = model.read([item.text for item in part])
        for actual, expected in zip(predictions, part, strict=True):
            accepted += actual is not None
            correct += actual is not None and (actual.operation, actual.subject, actual.value) == (
                expected.operation, expected.subject.lower(), expected.value.lower() if expected.value else None,
            )
    return {"sentences": len(examples), "correct": correct, "accepted": accepted}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--seed", type=int, default=49091)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if min(args.steps, args.batch, args.width) < 1:
        parser.error("positive training dimensions are required")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed + 1)
    buckets = {"train": {}, "validation": {}}
    split_counts = {"train": 0, "validation": 0, "calibration": 0}
    for task in (1, 2, 3):
        for index, story in enumerate(stories(args.data, "train", task=task)):
            key = f"{task}:{index}".encode()
            digit = int.from_bytes(sha256(key).digest()[:4], "little") % 10
            bucket = "train" if digit < 4 else "validation" if digit < 6 else "calibration"
            split_counts[bucket] += 1
            if bucket == "calibration":
                continue
            for row in story:
                buckets[bucket][row["text"]] = annotate(row["text"])
    train, validation = list(buckets["train"].values()), list(buckets["validation"].values())
    vocabulary = {word: index + 2 for index, word in enumerate(sorted({word.lower() for item in train for word in tokenize(item.text)}))}
    model = NarrativeReader(vocabulary, width=args.width).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    settings = {"source_sha256": dataset_sha256(args.data), "seed": args.seed, "steps": args.steps,
                "batch": args.batch, "width": args.width, "train_unique_sentences": len(train),
                "validation_unique_sentences": len(validation), "operand_unknown_probability": .35,
                "story_partitions": split_counts, "partition_rule": "sha256(task:story) % 10; train 0..3, validation 4..5, calibration 6..9",
                "parameters": sum(parameter.numel() for parameter in model.parameters()), "provenance": capture(SOURCES)}
    write_json(args.output / "run.json", settings)
    started = perf_counter()
    best = (-1, -1)
    for step in range(1, args.steps + 1):
        chosen = torch.randint(len(train), (args.batch,), generator=generator).tolist()
        examples = [train[index] for index in chosen]
        ids, lengths, _ = model.encode([item.text for item in examples])
        roles = torch.full_like(ids, -100)
        for index, example in enumerate(examples):
            roles[index, :len(example.roles)] = torch.tensor(example.roles, device=args.device)
        dropped = torch.rand(ids.shape, device=args.device) < .35
        ids = torch.where(dropped & (roles > 0), 1, ids)
        operation_targets = torch.tensor([OPERATIONS.index(item.operation) for item in examples], device=args.device)
        role_logits, operation_logits = model(ids, lengths)
        loss = F.cross_entropy(role_logits.flatten(0, 1), roles.flatten()) + F.cross_entropy(operation_logits, operation_targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if step == 1 or step % 200 == 0 or step == args.steps:
            model.eval()
            measured = evaluate(model, validation, batch=128)
            score = measured["correct"], measured["accepted"]
            if score > best:
                best = score
                torch.save({"format": FORMAT, "model": model.state_dict(), "vocabulary": vocabulary,
                            "width": args.width, "step": step, "validation": measured,
                            "settings": settings}, args.output / "best.tmp")
                (args.output / "best.tmp").replace(args.output / "best.pt")
            row = {"step": step, "seconds": perf_counter() - started, "loss": float(loss),
                   "validation": measured, "best": best}
            with (args.output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")
            write_json(args.output / "status.json", {"phase": "running", **row})
            print(row, flush=True)
            model.train()
    report = {"phase": "finished", "checkpoint_sha256": file_sha256(args.output / "best.pt"),
              "checkpoint_bytes": (args.output / "best.pt").stat().st_size,
              "seconds": perf_counter() - started, "best_validation": best, "settings": settings}
    write_json(args.output / "report.json", report)


if __name__ == "__main__":
    main()
