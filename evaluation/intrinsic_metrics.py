"""Closed-book information and confidence metrics on fixed answer opportunities."""

from math import log2

import torch
from torch.nn import functional as F

from evaluation.intrinsic_facts import UNKNOWN, VALUES


ABSTAIN_ALL = 2.0


def log2x(value):
    return value * log2(value) if value else 0.


def fano_bits(accuracy):
    error = min(1 - accuracy, 1 - 1 / VALUES)
    return max(0., log2(VALUES) + log2x(error) + log2x(1 - error) - error * log2(VALUES - 1))


def rank_answers(logits):
    full = logits.float().softmax(-1)
    confidence, predicted = full[:, :VALUES].max(-1)
    return confidence, predicted, full.argmax(-1) != UNKNOWN


def calibrate(logits, answers, max_error):
    confidence, predicted, known = rank_answers(logits)
    order = torch.argsort(confidence[known], descending=True)
    ranked = confidence[known][order]
    correct = (predicted[known] == answers[known])[order]
    if not len(ranked):
        return ABSTAIN_ALL
    n = torch.arange(1, len(ranked) + 1, device=ranked.device)
    tie_end = torch.cat((ranked[1:] < ranked[:-1], torch.ones(1, dtype=torch.bool, device=n.device)))
    possible = n[tie_end & ((n - correct.cumsum(0)) / n <= max_error)]
    return float(ranked[possible[-1] - 1]) if len(possible) else ABSTAIN_ALL


def fixed_threshold_curve(logits, answers):
    """Report a diagnostic curve without choosing a threshold on the test set."""
    confidence, predicted, known = rank_answers(logits)
    correct = predicted == answers
    rows = []
    for threshold in (0., .25, .5, .75, .9, .95, .99, 1., ABSTAIN_ALL):
        mask = known & (confidence >= threshold)
        answered = int(mask.sum())
        errors = int((mask & ~correct).sum())
        rows.append({
            "threshold": threshold, "coverage": answered / len(answers),
            "answered": answered, "errors": errors,
            "answered_error_rate": errors / answered if answered else None,
        })
    return rows


def measure(logits, examples, threshold, unique_facts):
    confidence, predicted, known = rank_answers(logits)
    answered = known & (confidence >= threshold)
    correct = predicted == examples.answers
    kinds = {}
    for label in dict.fromkeys(examples.kinds):
        mask = torch.tensor([kind == label for kind in examples.kinds], device=logits.device)
        hits = int((correct & mask).sum())
        n = int(mask.sum())
        n_answered = int((answered & mask).sum())
        errors = int((answered & mask & ~correct).sum())
        kinds[label] = {"queries": n, "forced_correct": hits, "answered": n_answered,
                        "answered_errors": errors, "abstained": n - n_answered}
    # The selector may refuse any answer. Estimate bits from a separate forced-choice test.
    forced = kinds["random"]
    estimated_bits = unique_facts * fano_bits(forced["forced_correct"] / forced["queries"])
    total = int(answered.sum())
    errors = int((answered & ~correct).sum())
    return {"threshold": threshold, "coverage": total / len(answered), "answered": total,
            "errors": errors, "answered_error_rate": errors / total if total else None,
            "nll": float(F.cross_entropy(logits.float(), examples.answers)),
            "random_facts": unique_facts, "fano_bits_estimate": estimated_bits, "by_kind": kinds}
