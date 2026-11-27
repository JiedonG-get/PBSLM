"""Assess a supervised speech-intent probe on frozen Qwen3 representations."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from evaluation.dialogue_routing_development import DEFAULT_FIXTURE, ROUTES, decision_input, load_examples
from evaluation.online_learning_compare import normalized


INSTRUCTION = (
    "Read the incoming conversation message in context. Determine whether it directly requests "
    "a new answer, states a decided change to the active answer, or is background information."
)
DIAGNOSTIC = DEFAULT_FIXTURE.with_name("dialogue_routing_holdout_v1.json")
LAYERS = ("middle", "final")
RIDGES = (0.1, 1.0, 10.0)
BATCH_SIZE = 8


def feature_messages(row):
    return [
        {"role": "system", "content": INSTRUCTION},
        {"role": "user", "content": json.dumps(decision_input(row), ensure_ascii=False)},
    ]


def load_rows(path):
    source = path.read_bytes()
    _, rows = load_examples(source)
    return rows, hashlib.sha256(source).hexdigest()


def ensure_disjoint(development, diagnostic):
    for field in ("id", "input", "question"):
        def values(rows):
            return {normalized(row[field]) for row in rows if row[field] is not None}
        if values(development) & values(diagnostic):
            raise ValueError(f"development and diagnostic data overlap in {field}")


@torch.inference_mode()
def features(base, rows):
    chunks = {layer: [] for layer in LAYERS}
    calls = tokens = 0
    start = perf_counter()
    decoder = base.model.model
    for index in range(0, len(rows), BATCH_SIZE):
        prompts = [base.render_prompt(feature_messages(row)) for row in rows[index:index + BATCH_SIZE]]
        batch = base.tokenizer(
            prompts, padding=True, padding_side="left", add_special_tokens=False, return_tensors="pt",
        ).to(base.device)
        ids, mask = batch["input_ids"], batch["attention_mask"]
        if ids.shape[1] > base.limit:
            raise ValueError("probe prompt exceeds model context")
        states = decoder(
            input_ids=ids, attention_mask=mask, position_ids=(mask.cumsum(-1) - 1).clamp_min_(0),
            use_cache=False, output_hidden_states=True,
        ).hidden_states
        for layer, hidden in (("middle", states[len(states) // 2]), ("final", states[-1])):
            chunks[layer].append(hidden[:, -1, :].double().cpu())
        calls += 1
        tokens += mask.sum().item()
    return {key: torch.cat(parts) for key, parts in chunks.items()}, {
        "prefill_calls": calls, "input_tokens": tokens, "forward_seconds": perf_counter() - start,
    }


def ridge_logits(train, labels, test, penalty):
    """Fit class-balanced kernel ridge, with the center and weights from training only."""
    center = train.mean(dim=0)
    train = F.normalize(train - center, dim=-1)
    test = F.normalize(test - center, dim=-1)
    labels = torch.tensor([ROUTES.index(label) for label in labels], dtype=torch.long)
    targets = F.one_hot(labels, len(ROUTES)).to(dtype=train.dtype)
    class_counts = targets.sum(dim=0)
    if (class_counts == 0).any():
        raise ValueError("training fold must contain all intent classes")
    diagonal = penalty * class_counts[labels] / class_counts.mean()
    coefficients = torch.linalg.solve(train @ train.T + torch.diag(diagonal), targets)
    return test @ train.T @ coefficients


def question_folds(rows):
    questions = [normalized(row["question"]) if row["question"] else None for row in rows]
    for held_question in dict.fromkeys(questions):
        train, held = [], []
        for index, question in enumerate(questions):
            (held if question == held_question else train).append(index)
        yield train, held


def evaluate(rows, predicted):
    counts = Counter((row["expected_route"], prediction) for row, prediction in zip(rows,predicted,strict=True))
    totals = {route:sum(counts[route, actual] for actual in ROUTES) for route in ROUTES}
    return {
        "items": len(rows),
        "correct": sum(counts[route, route] for route in ROUTES),
        "recall": {route:counts[route, route] / totals[route] for route in ROUTES},
        "false_corrections": counts["speak", "revise"] + counts["listen", "revise"],
        "confusion": {ref:{actual:counts[ref, actual] for actual in ROUTES} for ref in ROUTES},
    }


def select_probe(features_by_layer, rows):
    expected = [row["expected_route"] for row in rows]
    grid = []
    for layer in LAYERS:
        x = features_by_layer[layer]
        for ridge in RIDGES:
            predictions = [None] * len(rows)
            for train, held in question_folds(rows):
                logits = ridge_logits(x[train], [expected[index] for index in train], x[held], ridge)
                for index, label in zip(held, logits.argmax(dim=-1).tolist(), strict=True):
                    predictions[index] = ROUTES[label]
            score = evaluate(rows, predictions)
            grid.append({
                "layer": layer, "ridge": ridge, "score": score,
                "macro_recall": sum(score["recall"].values()) / len(ROUTES),
            })
    selected = max(grid, key=lambda row: (row["macro_recall"], -row["score"]["false_corrections"], row["ridge"]))
    return selected, grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--development", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--diagnostic", type=Path, default=DIAGNOSTIC)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")

    from evaluation.local_qwen_adapter import LocalQwenAdapter
    from evaluation.provenance import capture

    development, train_hash = load_rows(args.development)
    diagnostic, diagnostic_hash = load_rows(args.diagnostic)
    ensure_disjoint(development, diagnostic)
    base = LocalQwenAdapter(args.model_dir, device=args.device, dtype="float16" if args.device.startswith("cuda") else "float32")
    device = base.model.device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    train, train_cost = features(base, development)
    selected, grid = select_probe(train, development)
    test, test_cost = features(base, diagnostic)
    layer = selected["layer"]
    logits = ridge_logits(train[layer], [row["expected_route"] for row in development],
                          test[layer], selected["ridge"])
    predicted = [ROUTES[i] for i in logits.argmax(dim=-1).tolist()]
    report = {
        "scope": "Archived 64-case diagnostic reused for exploration. No claim of an untouched confirmatory evaluation.",
        "format": "pbslm.frozen_dialogue_probe.v1",
        "development_sha256": train_hash,
        "diagnostic_sha256": diagnostic_hash,
        "model_sha256": base.file_hashes,
        "provenance": capture([
            "evaluation/frozen_dialogue_probe.py", "evaluation/local_qwen_adapter.py",
            "evaluation/dialogue_routing_development.py", "evaluation/online_learning_compare.py",
        ]),
        "selected_on_development_groups": selected,
        "development_grid": grid,
        "score": evaluate(diagnostic, predicted),
        "predictions": [
            {"id": row["id"], "route": route, "scores": values}
            for row,route,values in zip(diagnostic,predicted,logits.tolist(),strict=True)
        ],
        "resources": {
            "development": train_cost, "diagnostic": test_cost,
            "peak_torch_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"choice": selected, "diagnostic": report["score"], "resources": report["resources"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
