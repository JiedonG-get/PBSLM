"""Measure the room left by hard preservation of old token states."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from evaluation.duplex_growth_data import training_examples
from evaluation.duplex_weight_research import encode_examples
from models.duplex_lm import file_sha256, load_checkpoint
from runtime.duplex_tokens import DuplexTokenizer
from training.train_duplex_text import TextBatches, write_json


@torch.inference_mode()
def observations(model, inputs, probes):
    activations = [[] for _ in probes]
    hooks = []
    for layer, (block, probe) in enumerate(zip(model.blocks, probes, strict=True)):
        def observe(module, arguments, layer=layer, probe=probe):
            del module
            projected = F.gelu(F.linear(arguments[0], probe), approximate="tanh")
            activations[layer].append(projected.flatten(0, 1))

        hooks.append(block.up.register_forward_pre_hook(observe))
    try:
        for batch in inputs:
            model.encode(batch)
    finally:
        for hook in hooks:
            hook.remove()
    return [torch.cat(layer) for layer in activations]


def rank_profile(activations, widths):
    rows = []
    for layer, features in enumerate(activations):
        for width in widths:
            singular = torch.linalg.svdvals(features[:, :width].double())
            rows.append({
                "layer": layer, "width": width, "anchor_tokens": features.shape[0],
                "ranks_by_relative_threshold": {
                    str(threshold): int((singular > singular[0] * threshold).sum())
                    for threshold in (1e-2, 1e-4, 1e-6)
                },
                "min_over_max_singular_value": float(singular[-1] / singular[0]),
            })
    return rows


def equal_length_batches(items):
    groups = defaultdict(list)
    for item in items:
        groups[len(item)].append(item)
    return [torch.tensor(group, dtype=torch.long) for group in groups.values()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "corpus", "facts", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    seed = 671095
    torch.manual_seed(seed)
    corpus = TextBatches(args.corpus)
    tokenizer = DuplexTokenizer.load(corpus.tokenizer_path)
    model, checkpoint = load_checkpoint(args.base, corpus.tokenizer_path)
    model.eval()
    if checkpoint["progress"]["phase"] != 0:
        parser.error("use the phase-zero checkpoint to match the preserved facts")
    del checkpoint

    facts = json.loads(args.facts.read_text(encoding="utf-8"))
    new, old = training_examples(facts, 0)
    ids = [tokens for tokens, _ in encode_examples(tokenizer, [*new, *old], model.config.window)]
    widths = (64, 256, 512)
    probes = [
        torch.nn.Linear(model.config.width, max(widths), bias=False).weight.detach().clone()
        for _ in model.blocks
    ]
    factual = observations(model, equal_length_batches(ids), probes)
    generator = torch.Generator().manual_seed(seed)
    prose_ids = [corpus.draws(language, "train", length=96, count=4, generator=generator)[:, :-1]
                 for language in ("en", "zh")]
    prose = observations(model, prose_ids, probes)
    write_json(args.output, {
        "base_sha256": file_sha256(args.base), "facts_sha256": file_sha256(args.facts),
        "corpus_manifest_sha256": corpus.digest, "seed": seed,
        "fact_training_sequences": len(ids),
        "factual_anchor": rank_profile(factual, widths),
        "combined_anchor": rank_profile([torch.cat((fact, text)) for fact, text in zip(factual, prose, strict=True)],
                                        widths),
    })


if __name__ == "__main__":
    main()
