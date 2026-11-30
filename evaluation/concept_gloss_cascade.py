"""Compare prototype proposals with learned context-definition verification."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import resource

import torch

from evaluation.concept_gloss_ranker import GlossRanker, gloss_scores
from evaluation.concept_inventory import DATASETS, FILES, choose, summarize, targets, wordnet
from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json
from models.file_hash import file_sha256
from runtime.concept_proposer import ConceptProposer


def share_frozen_stem(proposer, ranker):
    base = proposer.encoder.model
    adapted = ranker.encoder
    if base.config.hidden_size != adapted.config.hidden_size or len(base.encoder.layer) != len(adapted.encoder.layer):
        raise ValueError("base and adapted encoders have different shapes")
    shared = [("embeddings", base.embeddings, adapted.embeddings)]
    shared.extend((index, original, updated) for index, (original, updated) in
                  enumerate(zip(base.encoder.layer, adapted.encoder.layer, strict=True))
                  if not any(parameter.requires_grad for parameter in updated.parameters()))
    for name, left, right in shared:
        if not all(torch.equal(a, b) for a, b in zip(left.parameters(), right.parameters(), strict=True)):
            raise ValueError("frozen weights differ from the base")
        if name == "embeddings":
            adapted.embeddings = left
        else:
            adapted.encoder.layer[name] = left
    return [name for name, _, _ in shared]


def prototype_scores(proposer, data, dictionary):
    rows = list(dict.fromkeys((tokens, anchor) for _, _, _, tokens, anchor, _ in data))
    query = proposer.query_vector(rows)
    addresses = {item: index for index, item in enumerate(rows)}
    results = {}
    for identity, lemma, pos, tokens, anchor, _ in data:
        options = [(sense, proposer.positions.get(f"wordnet3.0:{sense[0]}:{sense[1]}"))
                   for _, _, sense in dictionary.get((lemma, pos), ())]
        options = [(sense, index) for sense, index in options if index is not None]
        codes = proposer.codes[[index for _, index in options]].float()
        scores = torch.nn.functional.normalize(codes, dim=1) @ query[addresses[tokens, anchor]]
        results[identity] = {sense: score for (sense, _), score in zip(options, scores.tolist(), strict=True)}
    return results


def scaled(values):
    if not values:
        return {}
    low, high = min(values.values()), max(values.values())
    return {sense: (score - low) / max(1e-5, high - low) for sense, score in values.items()}


def score(data, prototype, gloss, keys):
    diagnostics, evaluated = [], Counter()
    for identity, _, _, _, _, keys_ in data:
        baseline = prototype[identity]
        verifier = gloss[identity]
        gold = {keys[item] for item in keys_ if item in keys}
        results = {}
        variants = {"prototype": baseline, "joint_full": verifier}
        order = sorted(baseline, key=lambda sense: (-baseline[sense], sense))
        for maximum in (2, 4, 8):
            candidates = order[:maximum] if order else sorted(verifier)
            variants[f"joint_top_{maximum}"] = {sense: verifier[sense] for sense in candidates}
        for weight in (.25, .5, .75):
            gloss_normalized, prototype_normalized = scaled(verifier), scaled(baseline)
            variants[f"fusion_{weight:.2f}"] = {sense: weight * value + (1 - weight) * prototype_normalized.get(sense, 0.)
                                              for sense, value in gloss_normalized.items()}
        if baseline and verifier:
            best_prototype, gap = choose(baseline)
            best_verifier, _ = choose(verifier)
            if best_prototype == best_verifier and gap is not None:
                variants["agreement"] = {best_prototype: baseline[best_prototype]}
        for method, values in variants.items():
            evaluated[method] += len(values)
            if not values:
                continue
            prediction, margin = choose(values)
            results[method] = {"sense": prediction, "margin": margin, "correct": prediction in gold}
        diagnostics.append({"id": identity, "predictions": results})
    return diagnostics, dict(evaluated)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--metric", type=Path, required=True)
    parser.add_argument("--single-pass", type=Path, required=True)
    parser.add_argument("--ranker", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    for name, digest in FILES.items():
        if file_sha256(args.inputs / name) != digest:
            raise ValueError(f"frozen input differs for {name}")
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    benchmark = {name: targets(args.inputs, name) for name in DATASETS}
    data = [entry for rows in benchmark.values() for entry in rows]
    dictionary, keys, glosses = wordnet(args.inputs / "wordnet-3.0.tar.gz", {(row[1], row[2]) for row in data})
    proposer = ConceptProposer(args.encoder, args.metric, args.device, single_pass=args.single_pass)
    ranker = GlossRanker.restore(args.encoder, args.ranker, args.device)
    allocated = torch.cuda.memory_allocated(ranker.device) if ranker.device.type == "cuda" else 0
    control = ["The bank approved a mortgage.", "The boat approached the bank."]
    glosses_control = ["a financial institution", "sloping land at the edge of a river"]
    original = ranker(control, glosses_control).cpu()
    shared = share_frozen_stem(proposer, ranker)
    if not torch.equal(original, ranker(control, glosses_control).cpu()):
        raise RuntimeError("weight sharing changed the ranker's logits")
    shared_allocated = torch.cuda.memory_allocated(ranker.device) if ranker.device.type == "cuda" else 0
    if ranker.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(ranker.device)
    parameters = {id(parameter): parameter for module in (proposer.encoder.model, ranker)
                  for parameter in module.parameters()}
    parameter_total = sum(parameter.numel() for parameter in parameters.values()) + sum(
        tensor.numel() for tensor in proposer.single_pass)
    assert parameter_total < 100_000_000
    results = {}
    for corpus, cases in benchmark.items():
        prototype = prototype_scores(proposer, cases, dictionary)
        gloss, timing = gloss_scores(ranker, cases, dictionary, glosses)
        rows, pairs = score(cases, prototype, gloss, keys)
        results[corpus] = {"pair_counts": pairs, "batched_per_pair_latency": timing,
                           "methods": {name: summarize(rows, name) for name in pairs}}
    atomic_json(args.output / "report.json", {"phase": "complete", "input_sha256": FILES, "results": results,
                "parameters": parameter_total, "shared_frozen_encoder_components": shared,
                "static_cuda_before_sharing_bytes": allocated, "static_cuda_after_sharing_bytes": shared_allocated,
                "ranker_sha256": file_sha256(args.ranker),
                "projection_sha256": file_sha256(args.single_pass), "prototype_sha256": file_sha256(args.metric),
                "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                "peak_cuda_bytes": torch.cuda.max_memory_allocated(ranker.device) if ranker.device.type == "cuda" else 0,
                "provenance": capture(("evaluation/concept_gloss_cascade.py", "evaluation/concept_gloss_ranker.py"))})


if __name__ == "__main__":
    main()
