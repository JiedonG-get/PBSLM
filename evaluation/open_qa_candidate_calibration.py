"""Fit an evidence reranker on calibration questions and audit it on held-out QA."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from math import log1p
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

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


def candidate_calibration_partition(identity):
    digest = sha256(f"candidate-ranker-v1:{identity}".encode()).digest()
    return "fit" if digest[0] < 128 else "cert"


def candidate_features(row, normalize, verifier=None):
    prediction = row["prediction"]
    candidates = prediction["evidence"]
    question_words = set(query_terms(row["question"]))
    scale = max(1, len(question_words))
    support = {}
    for candidate in candidates:
        key = normalize(candidate["answer"])
        support.setdefault(key, set()).add(normalized(candidate["title"]))
    best_margin = max((candidate["margin"] for candidate in candidates), default=0.)
    scores = verifier.verify(row["question"], candidates) if verifier is not None else [None] * len(candidates)
    for rank, (candidate, verification) in enumerate(zip(candidates, scores, strict=True), start=1):
        answer = candidate["answer"]
        key = normalize(answer)
        words = set(key.split())
        if not words:
            continue
        context = set(normalized(candidate["text"]).split())
        title = set(query_terms(candidate["title"]))
        values = [
            np.clip(candidate["margin"], -40, 40), np.clip(best_margin - candidate["margin"], 0, 40),
            rank, len(support[key]), len(words), len(words & question_words) / len(words),
            len(context & question_words) / scale, len(title & question_words) / scale,
            log1p(max(0., -candidate["retrieval_score"])),
            candidate["offset"][0] / max(1, len(candidate["text"])), int(answer == prediction["answer"]),
        ]
        if verification is not None:
            values.append(float(np.clip(verification, -20, 20)))
        yield values, exact_match(answer, row["aliases"], normalize=normalize)


def load_groups(run, verifier=None):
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
                part = candidate_calibration_partition(identity)
            elif row["split"] == "test":
                if row["overlaps_declared_fit_questions"]:
                    continue
                part = "test"
            else:
                raise ValueError("unrecognized question partition")
            partitions[part].add(identity)
            original = row["prediction"]
            groups[part].append((list(candidate_features(row, normalize, verifier)),
                                 exact_match(original["answer"], row["aliases"], normalize=normalize),
                                 original["answer"] is not None))
    if (partitions["fit"] & partitions["cert"] or partitions["test"] & (partitions["fit"] | partitions["cert"])
            or not all(groups.values())):
        raise ValueError("candidate calibration partitions are empty or overlap")
    return report, audit, groups


def predict(rows, candidate_scores):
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
        ranked = candidate_scores(np.asarray(values))
        chosen = int(ranked.argmax())
        scores.append(ranked[chosen])
        correctness.append(matches[chosen])
        eligible.append(True)
        counts.update(oracle_correct=any(matches), selected_correct=matches[chosen], selected_answered=1)
    return np.asarray(scores), np.asarray(correctness), np.asarray(eligible), counts


def fit_question_ranking(rows, mean, scale):
    """Learn which span outranks the alternatives from the same question."""
    rows = [candidates for candidates, _, _ in rows if candidates]
    maximum = max(map(len, rows))
    inputs = np.zeros((len(rows), maximum, len(mean)), dtype=np.float32)
    valid = torch.zeros(len(rows), maximum, dtype=torch.bool)
    targets = torch.zeros_like(valid)
    for index, candidates in enumerate(rows):
        values, correct = zip(*candidates, strict=True)
        inputs[index, :len(values)] = (np.asarray(values) - mean) / scale
        valid[index, :len(values)] = True
        targets[index, :len(values)] = torch.tensor(correct, dtype=torch.bool)
    torch.set_num_threads(2)
    torch.manual_seed(457532)
    batch_rng = torch.Generator().manual_seed(982502)
    model = nn.Sequential(nn.Linear(len(mean), 16), nn.SiLU(), nn.Linear(16, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.01)
    values = torch.from_numpy(inputs)
    for _ in range(16):
        for indices in torch.randperm(len(rows), generator=batch_rng).split(128):
            scores = model(values[indices]).squeeze(-1)
            available = valid[indices]
            matches = targets[indices]
            candidate_loss = F.binary_cross_entropy_with_logits(
                scores[available], matches[available].float(), pos_weight=scores.new_tensor(3.),
            )
            has_match = matches.any(dim=1)
            if has_match.any():
                ranked = scores[has_match].masked_fill(~available[has_match], -torch.inf)
                positive = ranked.masked_fill(~matches[has_match], -torch.inf)
                ordering_loss = (ranked.logsumexp(dim=1) - positive.logsumexp(dim=1)).mean()
                candidate_loss = candidate_loss + ordering_loss
            optimizer.zero_grad()
            candidate_loss.backward()
            optimizer.step()
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--question-ranking", action="store_true")
    parser.add_argument("--verifier", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    verifier = None
    verifier_hash = None
    parameters = 0
    if args.verifier is not None:
        from runtime.open_qa_reranker import PassageReranker

        report = json.loads((args.run / "report.json").read_bytes())
        receipt = json.loads((args.verifier / "report.json").read_bytes())
        training = receipt["settings"]
        verifier_hash = file_sha256(args.verifier / "model.safetensors")
        if receipt["phase"] != "finished" or verifier_hash != receipt["best_sha256"]:
            raise ValueError("verifier weights differ from the completed training receipt")
        if training.get("prediction_fitting"):
            audit = json.loads((args.run / "independent-audit.json").read_bytes())
            if (training["prediction_fitting"] != "candidate-ranker-v1:fit"
                    or training["prediction_sha256"] != audit["prediction_sha256"]):
                raise ValueError("paired verifier was not fitted on this run's designated fitting questions")
        else:
            expected = {entry["sha256"] for entry in report["test_exclusion_hashes"]}
            if not {training["training_sha256"], training["validation_sha256"]} <= expected:
                raise ValueError("verifier fitting data is missing from the audited training exclusions")
        verifier = PassageReranker(args.verifier, device=args.device)
        if verifier.parameters != training["parameters"]:
            raise ValueError("verifier parameter count differs from its training receipt")
        parameters = verifier.parameters
        if parameters + report["neural_parameters"] >= 100_000_000:
            raise ValueError("reader and verifier exceed the neural parameter limit")
    report, audit, groups = load_groups(args.run, verifier)
    fitting = [candidate for candidates, _, _ in groups["fit"] for candidate in candidates]
    if not fitting:
        raise ValueError("the fitting set has no retained candidates")
    matrix, labels = zip(*fitting, strict=True)
    mean, scale, weights = fit(np.asarray(matrix), np.asarray(labels))
    coefficients = {"mean": mean.tolist(), "scale": scale.tolist(), "weights": weights.tolist()}
    count = len(weights)
    if args.question_ranking:
        model = fit_question_ranking(groups["fit"], mean, scale)

        @torch.inference_mode()
        def candidate_scores(values):
            normalized_values = torch.from_numpy(((values - mean) / scale).astype(np.float32))
            return model(normalized_values).squeeze(-1).numpy()

        coefficients = {"mean": mean.tolist(), "scale": scale.tolist(),
                        "weights": {name: tensor.tolist() for name, tensor in model.state_dict().items()}}
        count = sum(parameter.numel() for parameter in model.parameters())
    else:
        def candidate_scores(values):
            return weights[0] + ((values - mean) / scale) @ weights[1:]

    fitted, _, fit_eligible, _ = predict(groups["fit"], candidate_scores)
    cert_scores, cert_correct, cert_eligible, cert_counts = predict(groups["cert"], candidate_scores)
    test_scores, test_correct, test_eligible, test_counts = predict(groups["test"], candidate_scores)
    result = study(fitted[fit_eligible], cert_scores, test_scores, (cert_correct, cert_eligible),
                   (test_correct, test_eligible))
    if parameters + report["neural_parameters"] + count >= 100_000_000:
        raise ValueError("the full candidate reranking system exceeds the parameter limit")
    write_json(args.output, {
        "phase": "finished", "dataset": report["dataset"], "original_parameters": report["neural_parameters"],
        "reranker_coefficients": count, "features": (*FEATURES, "verification_logit") if verifier else FEATURES,
        "verifier_parameters": parameters, "verifier_sha256": verifier_hash,
        "total_neural_parameters": report["neural_parameters"] + parameters + count,
        "verifier_peak_cuda_bytes": torch.cuda.max_memory_allocated() if verifier and args.device == "cuda" else 0,
        "fit_questions": len(groups["fit"]), "fit_candidates": len(fitting),
        "certification_counts": cert_counts, "held_out_counts": test_counts, "selective_results": result,
        "model": coefficients, "question_ranking": args.question_ranking,
        "prediction_sha256": audit["prediction_sha256"],
        "method": "rerank retained spans; hash-split reserved calibration questions before model fitting and threshold selection",
        "provenance": capture(("evaluation/open_qa_candidate_calibration.py",
                               "evaluation/open_qa_evidence_calibration.py", "runtime/open_qa_reranker.py")),
    })


if __name__ == "__main__":
    main()
