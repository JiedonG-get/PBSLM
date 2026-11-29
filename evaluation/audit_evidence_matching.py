"""Summarize matched evidence models and measure paired changes on the same questions."""

import argparse
from itertools import product
import json
from math import exp, lgamma, log
from pathlib import Path

import numpy as np

from models.file_hash import file_sha256
from training.train_duplex_text import write_json


MODES = ("span", "span-extended", "source-base", "source")


def read(folder):
    report = json.loads((folder / "report.json").read_bytes())
    record = folder / "heldout-correctness.npz"
    if file_sha256(record) != report["heldout_correctness_sha256"]:
        raise ValueError(f"paired test labels changed in {folder}")
    with np.load(record) as metrics:
        correct, baseline = metrics["correct"], metrics["baseline"]
    counts = report["test"]
    if (len(correct), int(correct.sum()), int(baseline.sum())) != (counts["questions"], counts["correct"], counts["baseline_correct"]):
        raise ValueError(f"paired counts differ from {folder}")
    return report, correct, baseline


def compare(base, treatment):
    up = int((treatment & ~base).sum())
    down = int((base & ~treatment).sum())
    total = up + down
    # Two-sided exact McNemar test conditions on discordant predictions.
    coefficient = lgamma(total + 1) - total * log(2)
    tail = sum(exp(coefficient - lgamma(i + 1) - lgamma(total - i + 1)) for i in range(min(up, down) + 1))
    return {"gained": up, "lost": down, "delta": up - down, "mcnemar_p_two_sided": min(2 * tail, 1.)}


def audit(args):
    report = {}
    for dataset, seed in product(("nq", "trivia"), (614971, 782151, 915389)):
        variants = {name: read(args.run / f"matched-{name}-{dataset}-{seed}") for name in MODES}
        reference = variants["span"]
        for item, correct, baseline in variants.values():
            if (item["source_prediction_sha256"], item["feature_receipt_sha256"]) != tuple(
                    reference[0][key] for key in ("source_prediction_sha256", "feature_receipt_sha256")):
                raise ValueError("ablations do not share evidence")
            if not np.array_equal(baseline, reference[2]) or len(correct) != len(reference[1]):
                raise ValueError("ablations do not share test question order")
        report[f"{dataset}-{seed}"] = {
            "accuracy_counts": {name: result[0]["test"]["correct"] for name, result in variants.items()},
            "test_questions": len(reference[1]),
            "pooling_only_same_basic_features": compare(reference[1], variants["source-base"][1]),
            "pooling_only_same_extended_features": compare(variants["span-extended"][1], variants["source"][1]),
            "extra_features_within_span": compare(reference[1], variants["span-extended"][1]),
            "extra_features_within_pooling": compare(variants["source-base"][1], variants["source"][1]),
        }
    write_json(args.output, {"phase": "finished", "tests": report,
               "scope": "paired comparisons by question at each training seed; p-values unadjusted across comparisons"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    audit(parser.parse_args())


if __name__ == "__main__":
    main()
