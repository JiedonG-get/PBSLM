"""Audit matched comparisons of evidence signal interventions."""

import argparse
from itertools import product
from pathlib import Path
from statistics import mean

from evaluation.audit_evidence_matching import compare, read
from training.train_duplex_text import write_json


SETUPS = ("witness", "reread")
DATASETS = ("nq", "trivia")
SEEDS = (614971, 782151, 915389)
VARIANTS = ("baseline", "strengthen", "separate", "amplify", "joint")


def experiments():
    return product(SETUPS, DATASETS, SEEDS, VARIANTS)


def label(setup, dataset, seed, variant):
    return f"signal-{setup}-{dataset}-{seed}-{variant}"


def summarize(run):
    outcomes = {}
    for setup, dataset, seed in product(SETUPS, DATASETS, SEEDS):
        reference, answers, _ = read(run / label(setup, dataset, seed, "baseline"))
        group = {}
        for variant in VARIANTS:
            report, predicted, _ = read(run / label(setup, dataset, seed, variant))
            matched = ("feature_receipt_sha256", "source_prediction_sha256", "seed", "epochs", "mode", "source_drop_training")
            if any(report[name] != reference[name] for name in matched):
                raise ValueError("score intervention uses different evidence or training settings")
            counts = report["test"]
            certified = report["risk"]["best_certification_claim_at_20pct_coverage"]
            group[variant] = {"correct": counts["correct"], "questions": counts["questions"],
                              "top_three": counts["correct_in_top_three"], "mean_reciprocal_rank": counts["mean_reciprocal_rank"],
                              "candidate_oracle": counts["oracle"], "paired_vs_baseline": compare(answers, predicted),
                              "certified_test": report["risk"]["test"],
                              "lowest_calibration_upper_at_twenty_percent": certified["error_upper"] if certified else None,
                              "total_parameters": report["total_parameters"]}
        outcomes[f"{setup}-{dataset}-{seed}"] = group
    comparison_count = len(SETUPS) * len(DATASETS) * len(SEEDS) * (len(VARIANTS) - 1)
    aggregate = {}
    for setup, dataset, variant in product(SETUPS, DATASETS, VARIANTS):
        rows = [outcomes[f"{setup}-{dataset}-{seed}"][variant] for seed in SEEDS]
        if variant != "baseline":
            for row in rows:
                paired = row["paired_vs_baseline"]
                paired["mcnemar_p_bonferroni"] = min(1., comparison_count * paired["mcnemar_p_two_sided"])
        aggregate[f"{setup}-{dataset}-{variant}"] = {
            "questions": rows[0]["questions"], "correct_by_seed": [row["correct"] for row in rows],
            "mean_correct": mean(row["correct"] for row in rows), "mean_top_three": mean(row["top_three"] for row in rows),
            "mean_reciprocal_rank": mean(row["mean_reciprocal_rank"] for row in rows),
            "mean_paired_delta": mean(row["paired_vs_baseline"]["delta"] for row in rows),
            "coverage_by_seed": [row["certified_test"]["coverage"] for row in rows]}
    return {"phase": "finished", "paired_comparison_count": comparison_count, "results": outcomes, "seed_summary": aggregate,
            "scope": "repeated fixed official holdouts; each seed is a robustness check over the same questions"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, summarize(args.run))


if __name__ == "__main__":
    main()
