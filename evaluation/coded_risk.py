"""Fixed-threshold selective risk with exact binomial upper confidence bounds."""

from math import exp, lgamma, log, log1p


THRESHOLDS = (0., .5, .8, .9, .95, .99, .995, .999)
ABSTAIN_ALL = 2.


def binomial_cdf(k, n, p):
    if p == 0:
        return 1.
    if p == 1:
        return float(k == n)
    terms = [lgamma(n + 1) - lgamma(j + 1) - lgamma(n - j + 1)
             + j * log(p) + (n - j) * log1p(-p) for j in range(k + 1)]
    peak = max(terms)
    return exp(peak) * sum(exp(item - peak) for item in terms)


def risk_upper(errors, answered, delta):
    if not 0 < delta < 1 or not 0 <= errors <= answered:
        raise ValueError("invalid risk bound counts or confidence level")
    if answered == 0 or errors == answered:
        return 1.
    lower, upper = errors / answered, 1.
    for _ in range(48):
        middle = (lower + upper) / 2
        if binomial_cdf(errors, answered, middle) > delta:
            lower = middle
        else:
            upper = middle
    return upper


def calibrate(rows, *, maximum_risk=.01, delta=.05):
    results = []
    for threshold in THRESHOLDS:
        accepted = [row for row in rows if row["confidence"] >= threshold and row["prediction"] is not None]
        errors = sum(row["prediction"] != row["target"] for row in accepted)
        bound = risk_upper(errors, len(accepted), delta / len(THRESHOLDS))
        results.append({"threshold": threshold, "answered": len(accepted), "errors": errors,
                        "risk_upper": bound, "passes": bound <= maximum_risk})
    passing = [entry for entry in results if entry["passes"]]
    chosen = max(passing, key=lambda entry: entry["answered"])["threshold"] if passing else ABSTAIN_ALL
    return {"threshold": chosen, "maximum_risk": maximum_risk, "delta": delta,
            "selection": "Bonferroni-corrected one-sided Clopper-Pearson", "candidates": results}


def score(rows, threshold):
    answered = [row for row in rows if row["confidence"] >= threshold and row["prediction"] is not None]
    errors = sum(row["prediction"] != row["target"] for row in answered)
    known = sum(row["target"] is not None for row in rows)
    correct = sum(row["prediction"] == row["target"] for row in answered)
    return {"questions": len(rows), "known": known, "answered": len(answered), "correct": correct,
            "errors": errors, "coverage": len(answered) / len(rows) if rows else 0.,
            "known_correct_coverage": correct / known if known else 0.,
            "answered_error_rate": errors / len(answered) if answered else None,
            "unknown_false_answers": sum(row["target"] is None for row in answered)}
