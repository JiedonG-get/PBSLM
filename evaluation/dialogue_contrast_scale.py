"""Measure how many matched training groups improve dialogue routing."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import resource

import torch

from evaluation.dialogue_contrast_data import generate_splits
from evaluation.dialogue_contrast_probe import HOLDOUT, decisions, digest_rows, evaluate, legacy_predictions, select
from evaluation.dialogue_routing_development import DEFAULT_FIXTURE, load_examples
from evaluation.frozen_dialogue_probe import LAYERS, ensure_disjoint, features, ridge_logits


MANIFEST = Path(__file__).with_name("fixtures") / "dialogue_contrast_scale_v1.json"
TRAIN_GROUPS = (0, 8, 16, 32, 48)
SEED = 101
VALIDATION_GROUPS = 16
TEST_GROUPS = 16


def group_number(row):
    return int(row["group"].rsplit("-", 1)[1])


def freeze_corpus():
    """Freeze the generator inputs, split boundaries and digests without large duplicate files."""
    data = generate_splits(
        seed=SEED, train_per_language=TRAIN_GROUPS[-1],
        valid_per_language=VALIDATION_GROUPS + TEST_GROUPS,
    )
    end_of_validation = TRAIN_GROUPS[-1] + VALIDATION_GROUPS
    corpus = {
        "train": data["train"],
        "validation": [row for row in data["validation"] if group_number(row) < end_of_validation],
        "generated_test": [row for row in data["validation"] if group_number(row) >= end_of_validation],
    }
    prior_splits = []
    for name, rows in corpus.items():
        if len({row["id"] for row in rows}) != len(rows):
            raise ValueError(f"repeated event ID in {name}")
        ensure_disjoint(prior_splits, rows)
        prior_splits.extend(rows)
    manifest = {
        "format": "pbslm.dialogue_contrast_scale_fixture.v1",
        "seed": SEED,
        "train_groups_per_language": list(TRAIN_GROUPS),
        "validation_groups_per_language": VALIDATION_GROUPS,
        "generated_test_groups_per_language": TEST_GROUPS,
        "counts": {name: len(rows) for name, rows in corpus.items()},
        "sha256": {name: digest_rows(rows) for name, rows in corpus.items()},
        "authored_development_sha256": hashlib.sha256(DEFAULT_FIXTURE.read_bytes()).hexdigest(),
        "published_diagnostic_sha256": hashlib.sha256(HOLDOUT.read_bytes()).hexdigest(),
    }
    return corpus, manifest


def training_indices(train, groups):
    indices = [index for index, row in enumerate(train) if group_number(row) < groups]
    seen = {language: {train[index]["group"] for index in indices if train[index]["language"] == language}
            for language in ("en", "zh")}
    if any(len(actual) != groups for actual in seen.values()):
        raise ValueError("training subsets must select the same number of groups in each language")
    return indices


def validation_priority(config):
    score = config["validation"]
    return (
        config["passes_validation_gates"], score["macro_recall"], -score["false_corrections"],
        -config["groups_per_language"], config["revise_margin"],
    )


def fit_candidates(corpus, authored, representations):
    train, validation = corpus["train"], corpus["validation"]
    candidates = []
    for groups in TRAIN_GROUPS:
        indices = training_indices(train, groups)
        rows = authored + [train[index] for index in indices]
        train_x = {
            layer: torch.cat((representations["authored"][layer], representations["train"][layer][indices]))
            for layer in LAYERS
        }
        labels = [row["expected_route"] for row in rows]
        config, _ = select(train_x, labels, representations["validation"], validation)
        config = {**config, "groups_per_language": groups, "training_examples": len(rows)}
        candidates.append((config, train_x[config["layer"]], labels))
    return candidates


def run_study(base, corpus, authored, diagnostic):
    inputs = {"authored": authored, **corpus, "published_diagnostic": diagnostic}
    resources = {}
    representation = {}
    for name in ("authored", "train", "validation"):
        representation[name], resources[name] = features(base, inputs[name])
        print(f"Extracted {name}: {len(inputs[name])}", flush=True)
    candidates = fit_candidates(corpus, authored, representation)
    best = max((config for config, _, _ in candidates), key=validation_priority)
    results = {}
    for split in ("generated_test", "published_diagnostic"):
        rows = inputs[split]
        test_x, resources[split] = features(base, rows)
        baseline, baseline_calls, resources[f"{split}_prompt"] = legacy_predictions(base, rows)
        detailed = []
        for config, train, labels in candidates:
            logits = ridge_logits(train, labels, test_x[config["layer"]], config["ridge"])
            outputs = decisions(logits, config["revise_margin"])
            detailed.append({
                "groups_per_language": config["groups_per_language"],
                "score": evaluate(rows, outputs),
                "predictions": [
                    {"id": row["id"], "route": output, "logits": values}
                    for row, output, values in zip(rows, outputs, logits.tolist(), strict=True)
                ],
            })
        results[split] = {
            "legacy_prompt": {
                "score": evaluate(rows, baseline),
                "predictions": [
                    {**call, "route": output}
                    for call, output in zip(baseline_calls, baseline, strict=True)
                ],
            },
            "matched_readout": detailed,
        }
        print(f"Scored {split}: {len(rows)}", flush=True)
    return {
        "selected_on_validation": best,
        "validation_by_training_size": [config for config, _, _ in candidates],
        "test_results": results,
        "resources": resources,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--print-manifest", action="store_true")
    args = parser.parse_args()
    corpus, frozen = freeze_corpus()
    if args.print_manifest:
        if args.model_dir or args.output:
            parser.error("--print-manifest does not run a model")
        print(json.dumps(frozen, ensure_ascii=False, indent=2))
        return
    if args.model_dir is None or args.output is None or args.output.exists():
        parser.error("provide a model directory and a new output path")
    manifest = args.manifest.read_bytes()
    if json.loads(manifest) != frozen:
        raise ValueError("generated corpus does not match the committed fixture manifest")

    from evaluation.local_qwen_adapter import LocalQwenAdapter
    from evaluation.provenance import capture

    _, authored = load_examples(DEFAULT_FIXTURE.read_bytes())
    _, diagnostic = load_examples(HOLDOUT.read_bytes())
    for rows in corpus.values():
        ensure_disjoint(authored + diagnostic, rows)
    ensure_disjoint(authored, diagnostic)

    base = LocalQwenAdapter(
        args.model_dir, device=args.device,
        dtype="float16" if args.device.startswith("cuda") else "float32",
    )
    device = base.model.device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    result = run_study(base, corpus, authored, diagnostic)
    report = {
        "format": "pbslm.dialogue_contrast_scale.v1",
        "scope": "Sample-size diagnostic. The generated test uses new entities and shared templates; the authored diagnostic was previously published.",
        "fixture_manifest_sha256": hashlib.sha256(manifest).hexdigest(),
        "fixture": frozen,
        "model_sha256": base.file_hashes,
        "device": str(device),
        "config": {"dtype": str(base.dtype), "torch_threads": torch.get_num_threads()},
        **result,
        "provenance": capture([
            "evaluation/dialogue_contrast_scale.py", "evaluation/dialogue_contrast_data.py",
            "evaluation/dialogue_contrast_probe.py", "evaluation/frozen_dialogue_probe.py",
            "evaluation/dialogue_routing_development.py", "evaluation/local_qwen_adapter.py",
            "runtime/continual_chat.py",
        ]),
    }
    report["resources"]["peak_process_rss_kib_linux"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report["resources"]["peak_torch_cuda_bytes"] = (
        torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"selected_on_validation": result["selected_on_validation"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
