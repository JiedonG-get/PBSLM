"""Attribute matched open-QA failures to retrieval, candidate spans, and ranking."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

from models.duplex_lm import file_sha256
from runtime.open_qa import benchmark_normalizer, exact_match
from training.train_duplex_text import write_json


def analyze(run):
    report = json.loads((run / "report.json").read_bytes())
    normalize = benchmark_normalizer(report["dataset"])
    predictions = run / "predictions.jsonl.gz"
    counts = Counter()
    identity = []
    with gzip.open(predictions, "rt", encoding="utf-8") as stream:
        for example in map(json.loads, stream):
            if example["split"] != "test":
                continue
            contains_alias = example["retrieval_answer_present"]
            guess = example["prediction"]
            correct = exact_match(guess["answer"], example["aliases"], normalize=normalize)
            retained = any(exact_match(span["answer"], example["aliases"], normalize=normalize)
                           for span in guess["evidence"])
            confidence_half = guess["confidence"] >= .5
            counts.update(questions=1, answer_alias_in_retrieved_text=contains_alias, exact_match=correct,
                          correct_span_retained=retained, correct_span_not_ranked_first=retained and not correct,
                          correct_span_not_retained_despite_alias=contains_alias and not retained,
                          candidates_at_or_above_half=confidence_half, correct_at_or_above_half=correct and confidence_half)
            identity.append((example["id"], contains_alias))
    if counts["exact_match"] != report["test"]["correct"] or counts["questions"] != report["test"]["questions"]:
        raise ValueError(f"recorded exact matches differ in {run}")
    return report, {"counts": dict(counts), "prediction_sha256": file_sha256(predictions),
                    "parameter_count": report["neural_parameters"]}, identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    comparison = {}
    signature = identity = None
    for run in args.run:
        report, result, rows = analyze(run)
        keys = ("dataset", "stage", "question_sha256", "knowledge_sha256", "top_k",
                "retrieval_pool", "rerank", "focused_retrieval")
        current = {key: report[key] for key in keys}
        if signature is None:
            signature, identity = current, rows
        if signature != current or identity != rows:
            raise ValueError(f"reader {run} did not receive the same question and retrieval conditions")
        comparison[run.name] = result
    write_json(args.output, {
        "matched_configuration": signature, "readers": comparison,
        "interpretation": "Alias presence is a lexical measure. Retained-span oracle benefits from labels and is diagnostic only.",
    })


if __name__ == "__main__":
    main()
