"""Measure learned bilingual graph-ID queries and random unknown-address behavior."""

import argparse
import gzip
import json
from pathlib import Path
import random

import numpy as np
import torch

from evaluation.coded_risk import calibrate, score
from evaluation.graph_queries import FORMS
from evaluation.provenance import capture
from models.address_reader import load_reader
from models.duplex_lm import file_sha256
from models.graph_codes import GraphCodes
from training.train_duplex_text import write_json


def questions(keys, seed, split, count):
    generator = random.Random(seed)
    examples = []
    for _ in range(count):
        key = int(keys[generator.randrange(len(keys))])
        subject, relation = key >> 20, key & ((1 << 20) - 1)
        mode = generator.random()
        if mode < .2:
            subject = generator.randrange(1, 100000000)
        text = generator.choice(FORMS[split]).format(site=subject, region=relation)
        ambiguous = .2 <= mode < .3
        if ambiguous:
            text += f" Compare Q{subject + 1} and P{relation + 1}."
        examples.append((text, subject, relation, ambiguous))
    return examples


def predict(reader, exact, memory, examples):
    rows = []
    for start in range(0, len(examples), 128):
        part = examples[start:start + 128]
        addresses = reader.read([entry[0] for entry in part])
        for (text, subject, relation, ambiguous), address in zip(part, addresses, strict=True):
            target = exact.answer(subject, relation) if not ambiguous else None
            prediction = memory.answer(address.site, address.region) if address is not None else None
            rows.append({"question": text, "subject": subject, "relation": relation, "ambiguous": ambiguous,
                         "prediction": prediction, "target": target,
                         "confidence": address.confidence if address else 0.,
                         "address": (address.site, address.region) if address else None,
                         "address_correct": (address is None and ambiguous) or (
                             address is not None and not ambiguous and address.site == subject and address.region == relation)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--knowledge", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--questions", type=int, default=8192)
    args = parser.parse_args()
    if args.questions < 1:
        parser.error("positive query count is required")
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    reader, _ = load_reader(args.checkpoint)
    if reader.address_kind != "graph":
        raise ValueError("a graph-address reader is required")
    rows = {}
    with GraphCodes(args.knowledge, exact_membership=True) as exact, GraphCodes(args.knowledge) as coded:
        for split, seed in (("calibration", 129771), ("test", 877613), ("challenge", 519817)):
            phrasing = "validation" if split == "calibration" else "evaluation" if split == "test" else "challenge"
            examples = questions(exact.keys, seed, phrasing, args.questions)
            for name, memory in (("exact", exact), ("algebraic", coded)):
                predictions = predict(reader, exact, memory, examples)
                rows[(split, name)] = predictions
                with gzip.open(args.output / f"{split}-{name}.jsonl.gz", "wt", encoding="utf-8") as stream:
                    for entry in predictions:
                        stream.write(json.dumps(entry) + "\n")
        results = {}
        for name in ("exact", "algebraic"):
            selected = calibrate(rows[("calibration", name)])
            results[name] = {"calibration": selected, "test": score(rows[("test", name)], selected["threshold"]),
                             "challenge": score(rows[("challenge", name)], selected["threshold"]),
                             "test_address_correct": sum(row["address_correct"] for row in rows[("test", name)])}
    report = {"phase": "finished", "checkpoint_sha256": file_sha256(args.checkpoint),
              "checkpoint_bytes": args.checkpoint.stat().st_size, "knowledge_manifest_sha256": file_sha256(args.knowledge / "manifest.json"),
              "results": results, "provenance": capture(("evaluation/eval_graph_queries.py", "evaluation/graph_queries.py",
                                                          "models/address_reader.py", "models/graph_codes.py"))}
    write_json(args.output / "report.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
