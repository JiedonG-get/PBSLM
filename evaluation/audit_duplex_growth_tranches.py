"""Measure how each added feed-forward tranche affects the trained model."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path

import torch

from evaluation.duplex_growth_data import evaluation_examples
from evaluation.duplex_weight_research import evaluate
from models.duplex_lm import file_sha256, load_checkpoint
from runtime.duplex_tokens import DuplexTokenizer
from training.train_duplex_text import TextBatches, write_json


@contextmanager
def zero_output_columns(model, columns):
    with torch.no_grad():
        originals = []
        for block in model.blocks:
            weights = block.down.weight[:, columns]
            originals.append((weights, weights.clone()))
            weights.zero_()
    try:
        yield
    finally:
        with torch.no_grad():
            for weights, original in originals:
                weights.copy_(original)


def metrics_only(result):
    return {key: result[key] for key in ("facts", "prose_token_loss", "free_text")}


def answer_changes(reference, variant):
    groups = {}
    for left, right in zip(reference["examples"], variant["examples"], strict=True):
        if (left["group"], left["prompt"]) != (right["group"], right["prompt"]):
            raise ValueError("ablation cases do not match")
        group = groups.setdefault(left["group"], {"answers_changed": 0, "continuations_changed": 0})
        if left["output"] != right["output"]:
            group["continuations_changed"] += 1
        if left["output"].partition(".")[0].strip().casefold() != right["output"].partition(".")[0].strip().casefold():
            group["answers_changed"] += 1
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "corpus", "facts", "manifest", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    corpus = TextBatches(args.corpus)
    tokenizer = DuplexTokenizer.load(corpus.tokenizer_path)
    model, saved = load_checkpoint(args.checkpoint, corpus.tokenizer_path)
    device = torch.device(args.device)
    model.to(device)
    phase = saved["progress"]["phase"]
    del saved
    facts = json.loads(args.facts.read_bytes())
    manifest = json.loads(args.manifest.read_bytes())
    if file_sha256(args.facts) != manifest["facts_sha256"] or corpus.digest != manifest["corpus_manifest_sha256"]:
        raise ValueError("facts or corpus do not match the run manifest")
    tranche_width = manifest["extra_per_phase"]
    tranche_count = min(phase + 1, 4)
    width = model.blocks[0].up.out_features
    original_width = width - tranche_width * tranche_count
    if original_width <= 0 or model.config.ffn_width != width:
        raise ValueError("expected a trained, expanded feed-forward model")
    cases = evaluation_examples(facts, phase)
    normal = evaluate(model, tokenizer, corpus, cases, device, full=True)
    results = {}
    variants = [(f"tranche_{index}", slice(start, start + tranche_width))
                for index, start in enumerate(range(original_width, width, tranche_width))]
    variants.append(("all_added", slice(original_width, width)))
    for name, columns in variants:
        with zero_output_columns(model, columns):
            variant = evaluate(model, tokenizer, corpus, cases, device, full=True)
        results[name] = {"columns_masked_per_layer": columns.stop - columns.start,
                         "metrics": metrics_only(variant), "effect": answer_changes(normal, variant)}
    write_json(args.output, {
        "phase": phase, "checkpoint_sha256": file_sha256(args.checkpoint),
        "facts_sha256": manifest["facts_sha256"], "original_ffn_width": original_width,
        "trained_ffn_width": width, "normal": metrics_only(normal), "ablations": results,
    })


if __name__ == "__main__":
    main()
