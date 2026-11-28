"""Separate retrieval misses, answer-span misses and exact-match boundaries in QA."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

from models.duplex_lm import file_sha256
from runtime.open_qa import exact_match, normalized, token_f1
from training.train_duplex_text import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("provide a new diagnostic output")
    counts = Counter()
    examples = {}
    with gzip.open(args.run / "predictions.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["split"] != "test":
                continue
            counts["questions"] += 1
            prediction = row["prediction"]
            answer = prediction["answer"]
            if exact_match(answer, row["aliases"]):
                kind = "exact_correct"
            elif not row["retrieval_answer_present"]:
                kind = "retrieval_miss"
            elif any(exact_match(evidence["answer"], row["aliases"]) for evidence in prediction["evidence"]):
                kind = "candidate_ranking_miss"
            elif token_f1(answer or "", row["aliases"]) > .5:
                kind = "partial_answer_boundary"
            else:
                kind = "evidence_interpretation_miss"
            counts[kind] += 1
            if len(examples.setdefault(kind, [])) < 10:
                examples[kind].append({"id": row["id"], "question": row["question"], "aliases": row["aliases"],
                                       "answer": answer, "confidence": prediction["confidence"],
                                       "evidence_titles": [item["title"] for item in prediction["evidence"]]})
    write_json(args.output, {"counts": dict(counts), "examples": examples,
                            "predictions_sha256": file_sha256(args.run / "predictions.jsonl.gz"),
                            "diagnostic_only": "answer labels are used after all predictions are fixed"})


if __name__ == "__main__":
    main()
