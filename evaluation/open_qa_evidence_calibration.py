"""Measure selective risk using only signals available at answer time."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from evaluation.coded_risk import risk_upper
from evaluation.provenance import capture
from models.file_hash import file_sha256
from runtime.open_qa import benchmark_normalizer, exact_match, normalized, query_terms
from training.train_duplex_text import write_json


FEATURES = ("span_margin", "evidence_count", "source_agreement", "answer_words", "question_overlap",
            "evidence_question_overlap", "retrieval_strength", "best_margin_gap", "distinct_titles")
FRACTIONS = (.01, .025, .05, .10, .15, .20, .25, .35, .50, .75, 1.)
RISK, DELTA = .01, .05


def features(row):
    prediction = row["prediction"]
    answer = prediction["answer"] or ""
    evidence = prediction["evidence"]
    supporting = next((entry for entry in evidence if entry["answer"] == answer), None)
    question_words = set(query_terms(row["question"]))
    answer_words = answer.casefold().split()
    context = set(supporting["text"].casefold().split()) if supporting else set()
    gap = evidence[0]["margin"] - evidence[1]["margin"] if len(evidence) > 1 else 0.
    return [np.clip(prediction["margin"] or 0., -40, 40), len(evidence), prediction["agreement"],
            min(20, len(answer_words)), len(question_words.intersection(answer_words)) / max(1, len(answer_words)),
            len(question_words & context) / max(1, len(question_words)),
            np.log1p(max(0., -supporting["retrieval_score"])) if supporting else 0.,
            np.clip(gap, 0, 40), len({normalized(item["title"]) for item in evidence})]


def fit(matrix, labels):
    mean = matrix.mean(axis=0)
    scale = np.maximum(matrix.std(axis=0), 1e-6)
    design = np.column_stack((np.ones(len(matrix)), (matrix - mean) / scale))
    weights = np.zeros(design.shape[1])
    penalty = np.full(design.shape[1], .02)
    penalty[0] = 0.
    for _ in range(500):
        probability = 1 / (1 + np.exp(-np.clip(design @ weights, -30, 30)))
        gradient = design.T @ (probability - labels) / len(labels) + penalty * weights
        weights -= .15 * gradient
    return mean, scale, weights


def summarize(scores, correct, eligible, threshold):
    accepted = eligible & (scores >= threshold)
    answered = int(accepted.sum())
    errors = answered - int(correct[accepted].sum())
    return {"questions": len(scores), "coverage": answered / len(scores), "answered": answered,
            "correct": answered - errors, "errors": errors,
            "error_rate": errors / answered if answered else None}


def study(fit_scores, cert_scores, test_scores, cert, test):
    thresholds = np.unique(np.quantile(fit_scores, [1 - fraction for fraction in FRACTIONS]))
    claims = []
    for threshold in thresholds:
        result = summarize(cert_scores, *cert, threshold)
        upper = risk_upper(result["errors"], result["answered"], DELTA / len(thresholds))
        claims.append({**result, "threshold": float(threshold), "error_upper": upper})
    applicable = [claim for claim in claims if claim["error_upper"] <= RISK]
    selected = max(applicable, key=lambda claim: claim["answered"]) if applicable else None
    chosen = summarize(test_scores, *test, selected["threshold"] if selected else float("inf"))
    chosen["error_upper_95"] = risk_upper(chosen["errors"], chosen["answered"], .05) if chosen["answered"] else None
    at_twenty = min((claim for claim in claims if claim["coverage"] >= .20),
                    key=lambda claim: claim["error_upper"], default=None)
    return {"certification_curve": claims, "selected": selected, "test": chosen,
            "best_certification_claim_at_20pct_coverage": at_twenty}


def read_rows(run):
    from_report = json.loads((run / "report.json").read_bytes())
    audit = json.loads((run / "independent-audit.json").read_bytes())
    path = run / "predictions.jsonl.gz"
    if (not audit["verified"] or audit["report_sha256"] != file_sha256(run / "report.json")
            or audit["prediction_sha256"] != file_sha256(path)):
        raise ValueError("the cached held-out answers must match the independent audit")
    normalize = benchmark_normalizer(from_report["dataset"])
    groups = {"fit": [], "cert": [], "test": []}
    for_calibration, for_test = set(), set()
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            identity = normalized(row["question"])
            digest = sha256(f"evidence-gate-v1:{identity}".encode()).digest()
            if row["split"] == "calibration":
                group = "fit" if digest[0] < 128 else "cert"
                for_calibration.add(identity)
            elif row["split"] == "test":
                if row["overlaps_declared_fit_questions"]:
                    continue
                group = "test"
                for_test.add(identity)
            else:
                raise ValueError("unrecognized evaluation partition")
            prediction = row["prediction"]
            groups[group].append((features(row), prediction["confidence"], prediction["answer"] is not None,
                                  exact_match(prediction["answer"], row["aliases"], normalize=normalize)))
    if for_calibration & for_test or not all(groups.values()):
        raise ValueError("the selected partitions are empty or overlap")
    return from_report, audit, groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report, audit, groups = read_rows(args.run)
    def arrays(group):
        values, raw, eligible, labels = zip(*groups[group], strict=True)
        return np.array(values), np.array(raw), np.array(labels), np.array(eligible)

    train, raw_train, correctness, eligible = arrays("fit")
    cert, raw_cert, cert_correct, cert_eligible = arrays("cert")
    test, raw_test, test_correct, test_eligible = arrays("test")
    mean, scale, weights = fit(train[eligible], correctness[eligible])
    def predict(matrix):
        return weights[0] + ((matrix - mean) / scale) @ weights[1:]

    measurements = {}
    for name, fit_values, cert_values, test_values in (
        ("confidence_only", raw_train, raw_cert, raw_test),
        ("evidence_features", predict(train), predict(cert), predict(test)),
    ):
        measurements[name] = study(fit_values[eligible], cert_values, test_values,
                                   (cert_correct, cert_eligible), (test_correct, test_eligible))
    write_json(args.output, {
        "phase": "finished", "dataset": report["dataset"], "original_neural_parameters": report["neural_parameters"],
        "calibrator_parameters": len(weights), "fit_questions": len(train), "certification_questions": len(cert),
        "untouched_by_gate_fitting_test_questions": len(test), "maximum_selected_error_upper": RISK,
        "source_prediction_sha256": audit["prediction_sha256"], "score_features": FEATURES,
        "model": {"mean": mean.tolist(), "scale": scale.tolist(), "weights": weights.tolist()},
        "results": measurements,
        "selection": "hash-split preselected calibration into fitting and certification, fix grid on fit scores, then certify with a Bonferroni upper bound; held-out evaluation excludes declared training overlap",
        "scope": "follow-up analysis of the existing reader predictions; does not alter answer generation or the frozen original benchmark",
        "provenance": capture(("evaluation/open_qa_evidence_calibration.py", "evaluation/coded_risk.py")),
    })


if __name__ == "__main__":
    main()
