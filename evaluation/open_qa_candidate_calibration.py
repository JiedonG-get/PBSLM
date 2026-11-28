"""Fit an evidence reranker on calibration questions and audit it on held-out QA."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from math import log1p
from pathlib import Path

import numpy as np

from evaluation.open_qa_evidence_calibration import fit, study
from evaluation.provenance import capture
from models.file_hash import file_sha256
from runtime.open_qa import benchmark_normalizer, exact_match, normalized, query_terms
from training.train_duplex_text import write_json


FEATURES = (
    "margin", "margin_below_best", "ordinal", "supporting_titles", "answer_tokens",
    "question_answer_overlap", "question_passage_overlap", "question_title_overlap",
    "bm25_strength", "relative_span_position", "original_selection",
)


def candidate_features(row, normalize):
    prediction = row["prediction"]
    candidates = prediction["evidence"]
    question_words = set(query_terms(row["question"]))
    scale = max(1, len(question_words))
    support = {}
    for candidate in candidates:
        key = normalize(candidate["answer"])
        support.setdefault(key, set()).add(normalized(candidate["title"]))
    best_margin = max((candidate["margin"] for candidate in candidates), default=0.)
    for rank, candidate in enumerate(candidates, start=1):
        answer = candidate["answer"]
        key = normalize(answer)
        words = set(key.split())
        if not words:
            continue
        context = set(normalized(candidate["text"]).split())
        title = set(query_terms(candidate["title"]))
        yield [
            np.clip(candidate["margin"], -40, 40), np.clip(best_margin - candidate["margin"], 0, 40),
            rank, len(support[key]), len(words), len(words & question_words) / len(words),
            len(context & question_words) / scale, len(title & question_words) / scale,
            log1p(max(0., -candidate["retrieval_score"])),
            candidate["offset"][0] / max(1, len(candidate["text"])), int(answer == prediction["answer"]),
        ], exact_match(answer, row["aliases"], normalize=normalize)


def load_groups(run):
    report_path = run / "report.json"
    prediction_path = run / "predictions.jsonl.gz"
    report = json.loads(report_path.read_bytes())
    audit = json.loads((run / "independent-audit.json").read_bytes())
    if (not audit["verified"] or not audit["partition_integrity"]
            or audit["report_sha256"] != file_sha256(report_path)
            or audit["prediction_sha256"] != file_sha256(prediction_path)):
        raise ValueError("the retained span evidence does not match the independent audit")
    normalize = benchmark_normalizer(report["dataset"])
    groups = {"fit": [], "cert": [], "test": []}
    partitions = {"fit": set(), "cert": set(), "test": set()}
    with gzip.open(prediction_path, "rt", encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            identity = normalized(row["question"])
            if row["split"] == "calibration":
                digest = sha256(f"candidate-ranker-v1:{identity}".encode()).digest()
                part = "fit" if digest[0] < 128 else "cert"
            elif row["split"] == "test":
                if row["overlaps_declared_fit_questions"]:
                    continue
                part = "test"
            else:
                raise ValueError("unrecognized question partition")
            partitions[part].add(identity)
            original = row["prediction"]
            groups[part].append((list(candidate_features(row, normalize)),
                                 exact_match(original["answer"], row["aliases"], normalize=normalize),
                                 original["answer"] is not None))
    if (partitions["fit"] & partitions["cert"] or partitions["test"] & (partitions["fit"] | partitions["cert"])
            or not all(groups.values())):
        raise ValueError("candidate calibration partitions are empty or overlap")
    return report, audit, groups


def predict(rows, mean, scale, weights):
    scores, correctness, eligible = [], [], []
    counts = Counter()
    for candidates, original_correct, original_eligible in rows:
        counts.update(questions=1, original_correct=original_correct, original_answered=original_eligible)
        if not candidates:
            scores.append(0.)
            correctness.append(False)
            eligible.append(False)
            continue
        values, matches = zip(*candidates, strict=True)
        ranked = weights[0] + ((np.asarray(values) - mean) / scale) @ weights[1:]
        chosen = int(ranked.argmax())
        scores.append(ranked[chosen])
        correctness.append(matches[chosen])
        eligible.append(True)
        counts.update(oracle_correct=any(matches), selected_correct=matches[chosen], selected_answered=1)
    return np.asarray(scores), np.asarray(correctness), np.asarray(eligible), counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report, audit, groups = load_groups(args.run)
    fitting = [candidate for candidates, _, _ in groups["fit"] for candidate in candidates]
    if not fitting:
        raise ValueError("the fitting set has no retained candidates")
    matrix, labels = zip(*fitting, strict=True)
    mean, scale, weights = fit(np.asarray(matrix), np.asarray(labels))
    fitted, _, fit_eligible, _ = predict(groups["fit"], mean, scale, weights)
    cert_scores, cert_correct, cert_eligible, cert_counts = predict(groups["cert"], mean, scale, weights)
    test_scores, test_correct, test_eligible, test_counts = predict(groups["test"], mean, scale, weights)
    result = study(fitted[fit_eligible], cert_scores, test_scores, (cert_correct, cert_eligible),
                   (test_correct, test_eligible))
    write_json(args.output, {
        "phase": "finished", "dataset": report["dataset"], "original_parameters": report["neural_parameters"],
        "reranker_coefficients": len(weights), "features": FEATURES,
        "fit_questions": len(groups["fit"]), "fit_candidates": len(fitting),
        "certification_counts": cert_counts, "held_out_counts": test_counts, "selective_results": result,
        "model": {"mean": mean.tolist(), "scale": scale.tolist(), "weights": weights.tolist()},
        "prediction_sha256": audit["prediction_sha256"],
        "method": "rerank retained spans; hash-split reserved calibration questions before model fitting and threshold selection",
        "provenance": capture(("evaluation/open_qa_candidate_calibration.py", "evaluation/open_qa_evidence_calibration.py")),
    })


if __name__ == "__main__":
    main()
