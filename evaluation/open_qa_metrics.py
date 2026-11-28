"""Exact-answer risk and coverage on real open-domain questions."""

from evaluation.coded_risk import risk_upper
from runtime.open_qa import exact_match, token_f1


THRESHOLDS = (0., .5, .8, .9, .95, .99, .999, .9999, .99999, .999999)


def measure(rows, threshold=0., *, minimum_agreement=1):
    accepted = [row for row in rows if row["prediction"]["answer"] is not None
                and row["prediction"]["confidence"] >= threshold and row["prediction"]["agreement"] >= minimum_agreement]
    correct = sum(exact_match(row["prediction"]["answer"], row["aliases"]) for row in accepted)
    f1 = sum(token_f1(row["prediction"]["answer"] or "", row["aliases"]) for row in rows)
    return {"questions": len(rows), "answered": len(accepted), "correct": correct,
            "exact_match": correct / len(rows) if rows else 0., "coverage": len(accepted) / len(rows) if rows else 0.,
            "errors": len(accepted) - correct, "answered_error_rate": (len(accepted) - correct) / len(accepted) if accepted else None,
            "token_f1_all_predictions": f1 / len(rows) if rows else 0.}


def calibrate(rows, *, maximum_risk=.01, delta=.05):
    candidates = []
    for agreement in (1, 2, 3):
        for threshold in THRESHOLDS:
            measured = measure(rows, threshold, minimum_agreement=agreement)
            measured.update(threshold=threshold, minimum_agreement=agreement)
            measured["risk_upper"] = risk_upper(measured["errors"], measured["answered"], delta / (3 * len(THRESHOLDS)))
            candidates.append(measured)
    passing = [candidate for candidate in candidates if candidate["risk_upper"] <= maximum_risk]
    selected = max(passing, key=lambda item: item["answered"]) if passing else {"threshold": 2., "minimum_agreement": 1}
    return {"threshold": selected["threshold"], "minimum_agreement": selected["minimum_agreement"],
            "maximum_risk": maximum_risk, "delta": delta, "candidates": candidates,
            "independence_assumption": "questions exchangeable within the predeclared dataset split"}
