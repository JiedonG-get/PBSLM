"""Independent random-name trials for held-out phrase arrangements and uncertainty."""

import argparse
from dataclasses import asdict
import gzip
import json
from pathlib import Path

import torch

from evaluation.narrative_surfaces import generate
from evaluation.provenance import capture
from models.duplex_lm import file_sha256
from models.narrative_reader import load_narrative_reader
from models.relational_program import RelationalProgram
from training.train_duplex_text import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worlds", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=216971)
    args = parser.parse_args()
    if args.worlds < 1:
        parser.error("a positive independent world count is required")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    reader, _ = load_narrative_reader(args.checkpoint)
    examples = generate(args.seed, "holdout", args.worlds)
    counts = {}
    records = []
    for start in range(0, len(examples), 128):
        part = examples[start:start + 128]
        predictions = reader.read([example.text for example in part])
        for expected, actual in zip(part, predictions, strict=True):
            same = actual is not None and (actual.operation, actual.subject, actual.value) == (
                expected.operation, expected.subject, expected.value,
            )
            entry = counts.setdefault(expected.operation, {"questions": 0, "accepted": 0, "correct": 0, "errors": 0})
            entry["questions"] += 1
            entry["accepted"] += actual is not None
            entry["correct"] += same
            entry["errors"] += actual is not None and not same
            records.append({"expected": asdict(expected), "prediction": asdict(actual) if actual else None, "correct": same})
    for entry in counts.values():
        entry["coverage"] = entry["accepted"] / entry["questions"]
        entry["answered_error_rate"] = entry["errors"] / entry["accepted"] if entry["accepted"] else None
    with gzip.open(args.output / "predictions.jsonl.gz", "wt", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")
    report = {"phase": "finished", "seed": args.seed, "worlds": args.worlds, "by_operation": counts,
              "correct": sum(row["correct"] for row in counts.values()),
              "checkpoint_sha256": file_sha256(args.checkpoint), "checkpoint_bytes": args.checkpoint.stat().st_size,
              "provenance": capture(("evaluation/narrative_surface_control.py", "evaluation/narrative_surfaces.py",
                                      "models/narrative_reader.py"))}
    write_json(args.output / "report.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
