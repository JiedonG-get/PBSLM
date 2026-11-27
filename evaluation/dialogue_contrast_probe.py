"""Compare a matched-sample intent readout with small-data and prompt controls."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from time import perf_counter

from evaluation.dialogue_contrast_data import generate_splits
from evaluation.dialogue_routing_development import DEFAULT_FIXTURE, ROUTES, load_examples
from evaluation.frozen_dialogue_probe import LAYERS, RIDGES, ensure_disjoint, features, ridge_logits
from runtime.continual_chat import ROUTE_INSTRUCTION


HOLDOUT = DEFAULT_FIXTURE.with_name("dialogue_contrast_holdout_v1.json")
MARGINS = (0.0, 0.025, 0.05, 0.1, 0.2)
GATES = {"speak": 0.75, "revise": 0.75, "listen": 0.9}
SEED = 23


def digest_rows(rows):
    data = json.dumps(rows, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def decisions(logits, revise_margin):
    ranked = logits.topk(2, dim=-1)
    labels = [ROUTES[index] for index in ranked.indices[:, 0].tolist()]
    margins = (ranked.values[:, 0] - ranked.values[:, 1]).tolist()
    return [
        "listen" if label == "revise" and margin < revise_margin else label
        for label, margin in zip(labels, margins, strict=True)
    ]


def evaluate(rows, predicted):
    pairs = list(zip(rows, predicted, strict=True))
    counts = Counter((case["expected_route"], label) for case, label in pairs)
    totals = Counter(case["expected_route"] for case, _ in pairs)
    known = (*ROUTES, "interrupt")
    confusion = {label: {prediction: counts[label, prediction] for prediction in known} for label in ROUTES}
    if any(label not in known for _, label in pairs):
        raise ValueError("unknown predicted action")
    recall = {label: counts[label, label] / totals[label] for label in ROUTES if totals[label]}
    by_category = {}
    for case, prediction in pairs:
        if "category" not in case:
            continue
        result = by_category.setdefault(case["category"], {"items": 0, "correct": 0, "false_corrections": 0})
        result["items"] += 1
        result["correct"] += prediction == case["expected_route"]
        result["false_corrections"] += prediction == "revise" and case["expected_route"] != "revise"
    return {
        "items": len(pairs),
        "correct": sum(counts[label, label] for label in ROUTES),
        "recall": recall,
        "macro_recall": sum(recall.values()) / len(recall),
        "false_corrections": sum(counts[label, "revise"] for label in ("speak", "listen")),
        "false_speech": sum(counts["listen", label] for label in ("speak", "revise")),
        "confusion": confusion,
        "by_category": by_category,
    }


def select(train, labels, validation, reference):
    grid = []
    for layer in LAYERS:
        for penalty in RIDGES:
            scores = ridge_logits(train[layer], labels, validation[layer], penalty)
            for margin in MARGINS:
                report = evaluate(reference, decisions(scores, margin))
                clears = all(report["recall"][label] >= cutoff for label, cutoff in GATES.items())
                grid.append({"layer": layer, "ridge": penalty, "revise_margin": margin,
                             "passes_validation_gates": clears, "validation": report})
    chosen = max(grid, key=lambda row: (
        row["passes_validation_gates"], row["validation"]["macro_recall"],
        -row["validation"]["false_corrections"], row["revise_margin"],
    ))
    return chosen, grid


def legacy_predictions(base, rows):
    predictions, calls = [], []
    started = perf_counter()
    for row in rows:
        messages = [
            {"role": "system", "content": ROUTE_INSTRUCTION},
            {"role": "user", "content": (
                f"Active question: {row['question'] or '(none)'}\n"
                f"Recent observations: \nIncoming text: {row['input']}"
            )},
        ]
        answer, metrics = base.generate(messages, max_new_tokens=12)
        label = answer.strip().casefold().rstrip(".。")
        if label == "revise" and row["question"] is None:
            label = "listen"
        predictions.append(label if label in ROUTES else "interrupt")
        calls.append({"id": row["id"], "raw_label": answer, **metrics})
    return predictions, calls, {
        "seconds": perf_counter() - started,
        "calls": len(calls),
        "tokens": sum(row["input_tokens"] + row["output_tokens"] for row in calls),
    }


def compact(value):
    return {key: value[key] for key in ("items", "correct", "confusion", "false_corrections", "false_speech")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")

    import torch
    from evaluation.local_qwen_adapter import LocalQwenAdapter
    from evaluation.provenance import capture

    dev_data, holdout_data = DEFAULT_FIXTURE.read_bytes(), HOLDOUT.read_bytes()
    _, authored = load_examples(dev_data)
    _, holdout = load_examples(holdout_data)
    generated = generate_splits(seed=SEED)
    train, validation = generated["train"], generated["validation"]
    ensure_disjoint(train, validation)
    ensure_disjoint(train + authored, holdout)
    ensure_disjoint(validation + authored, holdout)
    base = LocalQwenAdapter(
        args.model_dir, device=args.device, dtype="float16" if args.device.startswith("cuda") else "float32",
    )
    device = base.model.device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    authored_x, authored_cost = features(base, authored)
    train_x, train_cost = features(base, train)
    validation_x, validation_cost = features(base, validation)
    methods = {
        "authored_32": (authored_x, authored),
        "matched_plus_authored": (
            {layer: torch.cat((train_x[layer], authored_x[layer])) for layer in LAYERS}, train + authored,
        ),
    }
    configs, grids = {}, {}
    for name, (representations, rows) in methods.items():
        labels = [row["expected_route"] for row in rows]
        configs[name], grids[name] = select(representations, labels, validation_x, validation)
        print(json.dumps({"selected": name, "layer": configs[name]["layer"],
                          "ridge": configs[name]["ridge"], "margin": configs[name]["revise_margin"],
                          "validation": compact(configs[name]["validation"])}), flush=True)
    held_x, held_cost = features(base, holdout)
    results, outputs = {}, {}
    for name, (representations, rows) in methods.items():
        config = configs[name]
        layer = config["layer"]
        logits = ridge_logits(representations[layer], [row["expected_route"] for row in rows],
                              held_x[layer], config["ridge"])
        predicted = decisions(logits, config["revise_margin"])
        results[name] = evaluate(holdout, predicted)
        outputs[name] = [{"id": row["id"], "route": label, "logits": scores}
                         for row,label,scores in zip(holdout,predicted,logits.tolist(),strict=True)]
    legacy, calls, legacy_cost = legacy_predictions(base, holdout)
    results["legacy_prompt"] = evaluate(holdout, legacy)
    outputs["legacy_prompt"] = [{**call, "route": label}
                                for call,label in zip(calls,legacy,strict=True)]

    report = {
        "format": "pbslm.matched_dialogue_probe.v1",
        "scope": "Timed dialogue is evaluated separately. This report scores single-input action classification.",
        "data": {
            "generator_seed": SEED, "generated_counts": {key: len(rows) for key,rows in generated.items()},
            "generated_sha256": {key: digest_rows(rows) for key,rows in generated.items()},
            "development_sha256": hashlib.sha256(dev_data).hexdigest(),
            "holdout_sha256": hashlib.sha256(holdout_data).hexdigest(),
        },
        "validation_gates": GATES, "chosen_on_validation": configs, "validation_grid": grids,
        "holdout_scores": results, "holdout_predictions": outputs,
        "resources": {
            "authored_features": authored_cost, "train_features": train_cost,
            "validation_features": validation_cost, "holdout_features": held_cost,
            "legacy_inference": legacy_cost,
            "peak_torch_cuda_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        },
        "model_sha256": base.file_hashes,
        "provenance": capture([
            "evaluation/dialogue_contrast_probe.py", "evaluation/dialogue_contrast_data.py",
            "evaluation/frozen_dialogue_probe.py", "evaluation/dialogue_routing_development.py",
            "evaluation/local_qwen_adapter.py", "runtime/continual_chat.py",
        ]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({name: compact(score) for name,score in results.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
