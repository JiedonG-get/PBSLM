"""Exact-answer risk and coverage on real open-domain questions."""

from evaluation.coded_risk import risk_upper
from runtime.open_qa import benchmark_normalizer, exact_match, token_f1


THRESHOLDS = (0., .5, .8, .9, .95, .99, .999, .9999, .99999, .999999)


def _outcomes(rows, dataset):
    normalize = benchmark_normalizer(dataset)
    outcomes = []
    total_f1 = 0.
    for row in rows:
        prediction = row["prediction"]
        answer = prediction["answer"]
        total_f1 += token_f1(answer or "", row["aliases"], normalize=normalize)
        if answer is not None:
            outcomes.append((prediction["confidence"], prediction["agreement"], exact_match(answer, row["aliases"], normalize=normalize)))
    return outcomes, total_f1


def _measure(outcomes, questions, total_f1, threshold, minimum_agreement):
    accepted = [correct for confidence, agreement, correct in outcomes if confidence >= threshold and agreement >= minimum_agreement]
    correct = sum(accepted)
    return {"questions": questions, "answered": len(accepted), "correct": correct,
            "exact_match": correct / questions if questions else 0., "coverage": len(accepted) / questions if questions else 0.,
            "errors": len(accepted) - correct, "answered_error_rate": (len(accepted) - correct) / len(accepted) if accepted else None,
            "token_f1_all_predictions": total_f1 / questions if questions else 0.}


def measure(rows, threshold=0., *, minimum_agreement=1, dataset=None):
    outcomes, total_f1 = _outcomes(rows, dataset)
    return _measure(outcomes, len(rows), total_f1, threshold, minimum_agreement)


def calibrate(rows, *, maximum_risk=.01, delta=.05, dataset=None):
    outcomes, total_f1 = _outcomes(rows, dataset)
    candidates = []
    for agreement in (1, 2, 3):
        for threshold in THRESHOLDS:
            measured = _measure(outcomes, len(rows), total_f1, threshold, agreement)
            measured.update(threshold=threshold, minimum_agreement=agreement)
            measured["risk_upper"] = risk_upper(measured["errors"], measured["answered"], delta / (3 * len(THRESHOLDS)))
            candidates.append(measured)
    passing = [candidate for candidate in candidates if candidate["risk_upper"] <= maximum_risk]
    selected = max(passing, key=lambda item: item["answered"]) if passing else {"threshold": 2., "minimum_agreement": 1}
    return {"threshold": selected["threshold"], "minimum_agreement": selected["minimum_agreement"],
            "maximum_risk": maximum_risk, "delta": delta, "candidates": candidates,
            "independence_assumption": "questions exchangeable within the predeclared dataset split"}
