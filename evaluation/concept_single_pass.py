"""Distill two-pass concept queries into one encoder pass."""

import argparse
from pathlib import Path
import resource
from time import perf_counter_ns

import torch

from evaluation.concept_inventory import DATASETS, FILES, targets, wordnet
from evaluation.concept_prototypes import SEMCOR_HASH, collect_examples, sentence_digest
from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json, quantiles
from models.file_hash import file_sha256
from runtime.concept_proposer import ConceptProposer


def features(proposer, rows):
    visible = proposer.encoder.encode(rows)
    masked = proposer.encoder.encode(rows, mask_target=True)
    reference = torch.cat((visible[:, :2].flatten(1), masked[:, 2]), dim=1)
    unit = torch.nn.functional.normalize(reference, dim=1)
    with torch.inference_mode():
        return visible.flatten(1).clone(), proposer.metric(unit).clone()


def fit(features_, targets_):
    means = features_.mean(dim=0)
    scaled = features_ - means
    expected = targets_.mean(dim=0)
    gram = scaled.T @ scaled
    penalty = torch.eye(gram.shape[0]) * .1
    weight = torch.linalg.solve(gram + penalty, scaled.T @ (targets_ - expected))
    return weight, expected - means @ weight


def audit(arrays, pair, data, rows, order, keys, proposer):
    students, teachers = arrays
    weights, bias = pair
    students = torch.nn.functional.normalize(students @ weights + bias, dim=1)
    selected = {occurrence: index for index, occurrence in enumerate(rows)}
    correct_teacher = correct_student = answered = overlap = 0
    for _, lemma, pos, tokens, index, gold in data:
        targets_ = {keys[key] for key in gold if key in keys}
        options = [sense for _, _, sense in order.get((lemma, pos), ())]
        options = [sense for sense in options if f"wordnet3.0:{sense[0]}:{sense[1]}" in proposer.positions]
        if not options:
            continue
        offsets = [proposer.positions[f"wordnet3.0:{pos}:{offset}"] for pos, offset in options]
        codes = torch.nn.functional.normalize(proposer.codes[offsets].float(), dim=1)
        item = selected[tokens, index]
        reference = options[int((codes @ teachers[item]).argmax())]
        candidate = options[int((codes @ students[item]).argmax())]
        answered += 1
        correct_teacher += reference in targets_
        correct_student += candidate in targets_
        overlap += reference == candidate
    return {"mentions": len(data), "answered": answered, "reference_correct": correct_teacher,
            "single_pass_correct": correct_student, "matching_choices": overlap,
            "mean_cosine": (teachers * students).sum(dim=1).mean().item()}


def latency(proposer, pair, contexts):
    weight, bias = pair
    times = {"reference": [], "single_pass": []}
    for index, row in enumerate(contexts):
        order = ("reference", "single_pass") if index % 2 == 0 else ("single_pass", "reference")
        for name in order:
            start = perf_counter_ns()
            if name == "reference":
                features(proposer, [row])
            else:
                value = proposer.encoder.encode([row]).flatten(1)
                torch.nn.functional.normalize(value @ weight + bias, dim=1)
            times[name].append(perf_counter_ns() - start)
    return {key: quantiles(value) for key, value in times.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--metric", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    for name, expected in {**FILES, "semcor.zip": SEMCOR_HASH}.items():
        if file_sha256(args.inputs / name) != expected:
            raise ValueError(f"frozen input differs for {name}")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    data = {name: targets(args.inputs, name) for name in DATASETS}
    examples = [row for values in data.values() for row in values]
    order, keys, _ = wordnet(args.inputs / "wordnet-3.0.tar.gz", {(row[1], row[2]) for row in examples})
    samples, _, provenance = collect_examples(args.inputs / "semcor.zip", set(order), keys,
                                               exclude={sentence_digest(row[3]) for row in examples}, maximum=3,
                                               seed=842053)
    training = list(dict.fromkeys(row for sense, items in sorted(samples.items()) for row in items))
    proposer = ConceptProposer(args.encoder, args.metric, args.device)
    if proposer.encoder.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(proposer.encoder.device)
    pair = fit(*features(proposer, training))
    weights = args.output / "single-pass.pt"
    torch.save({"format": "pbslm.concept_single_pass.v1", "weight": pair[0], "bias": pair[1],
                "metric_sha256": file_sha256(args.metric)}, weights)
    results = {}
    for name, labeled in data.items():
        contexts = list(dict.fromkeys((row[3], row[4]) for row in labeled))
        representations = features(proposer, contexts)
        results[name] = audit(representations, pair, labeled, contexts, order, keys, proposer)
    speed = latency(proposer, pair, contexts[:64])
    atomic_json(args.output / "report.json", {
        "phase": "complete", "training_contexts": len(training), "training_filter": provenance, "results": results,
        "single_query_encoder_latency": speed, "encoder_device": str(proposer.encoder.device),
        "single_pass_parameters": sum(tensor.numel() for tensor in pair),
        "single_pass_weights_bytes": weights.stat().st_size, "single_pass_sha256": file_sha256(weights),
        "metric_sha256": file_sha256(args.metric),
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(proposer.encoder.device)
        if proposer.encoder.device.type == "cuda" else 0,
        "provenance": capture(("evaluation/concept_single_pass.py", "runtime/concept_proposer.py",
                               "models/concept_context_encoder.py")),
    })


if __name__ == "__main__":
    main()
