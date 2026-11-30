"""Measure how pairwise sense decisions affect concept induction."""

import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from time import perf_counter_ns

import torch

from evaluation.concept_inventory import DATASETS, FILES, targets, wordnet
from evaluation.concept_wic import load_splits
from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json
from models.concept_context_encoder import ConceptContextEncoder, ConceptPairHead, pair_features
from models.file_hash import file_sha256


CUTS = (.5, .55, .60, .65, .70, .75, .80, .85, .90, .95)


def sentence_key(tokens):
    return sha256(" ".join(" ".join(tokens).casefold().split()).encode()).hexdigest()


def labeled_groups(selected, sense_keys, blocked):
    groups = defaultdict(list)
    counters = {"dropped_seen_sentences": 0, "dropped_multi_sense": 0}
    for id_, lemma, pos, tokens, anchor, gold in selected:
        if sentence_key(tokens) in blocked:
            counters["dropped_seen_sentences"] += 1
            continue
        senses = {sense_keys[key] for key in gold if key in sense_keys}
        if len(senses) != 1:
            counters["dropped_multi_sense"] += 1
            continue
        (sense,) = senses
        groups[lemma, pos].append((id_, tokens, anchor, sense))
    counts = {**counters, "lemmas_with_multiple_instances": sum(len(group) >= 2 for group in groups.values())}
    return [group for group in groups.values() if len(group) >= 2], counts


def proposals(group, embeddings, positions, ranker):
    addresses = [positions[tokens, anchor] for _, tokens, anchor, _ in group]
    left, right = zip(*combinations(range(len(group)), 2), strict=True)
    values = embeddings[addresses]
    inputs = pair_features(values[list(left)], values[list(right)])
    with torch.inference_mode():
        scored = ranker(inputs).sigmoid().tolist()
    return dict(zip(zip(left, right, strict=True), scored, strict=True))


def partition(size, weights, threshold, *, complete_link):
    parent = list(range(size))
    members = [{index} for index in range(size)]
    for (first, second), score in sorted(weights.items(), key=lambda pair: (-pair[1], pair[0])):
        if score < threshold:
            break
        left, right = parent[first], parent[second]
        if left == right:
            continue
        if complete_link and any(weights[min(a, b), max(a, b)] < threshold
                                 for a in members[left] for b in members[right]):
            continue
        for index in members[right]:
            parent[index] = left
        members[left].update(members[right])
        members[right].clear()
    return parent


def measure(groups, threshold, method):
    total = correct = false_merge = missed = clusters = 0
    for group, weight in groups:
        labels = [row[3] for row in group]
        if method == "surface":
            assignments = [0] * len(group)
        else:
            assignments = partition(len(group), weight, threshold, complete_link=method == "complete_link")
        clusters += len(set(assignments))
        for a, b in weight:
            same_gold = labels[a] == labels[b]
            merged = assignments[a] == assignments[b]
            correct += int(same_gold and merged)
            false_merge += int(merged and not same_gold)
            missed += int(same_gold and not merged)
            total += 1
    precision = correct / max(1, correct + false_merge)
    recall = correct / max(1, correct + missed)
    return {"pairs": total, "correct_merges": correct, "false_merges": false_merge, "missed_merges": missed,
            "precision": precision, "recall": recall, "clusters": clusters,
            "f_half": 1.25 * precision * recall / max(1e-9, .25 * precision + recall)}


def prepare(encoder, ranker, groups):
    rows = list(dict.fromkeys((tokens, anchor) for group in groups for _, tokens, anchor, _ in group))
    positions = {entry: index for index, entry in enumerate(rows)}
    embedded = encoder.encode(rows, mask_target=True)
    return [(group, proposals(group, embedded, positions, ranker)) for group in groups]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--wic", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    for filename, expected in FILES.items():
        if file_sha256(args.inputs / filename) != expected:
            raise ValueError(f"frozen input changed for {filename}")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    wic = load_splits(args.wic)
    blocked = {sentence_key(tokens) for fold in ("train", "dev") for example in wic[fold]
               for tokens, _ in (example.left, example.right)}
    _, senses, _ = wordnet(args.inputs / "wordnet-3.0.tar.gz", set())
    encoder = ConceptContextEncoder(args.encoder, args.device)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if saved["format"] != "pbslm.concept_pair.v1" or not saved["mask_target"]:
        raise ValueError("use the masked WiC classifier")
    ranker = ConceptPairHead(saved["width"]).eval()
    ranker.load_state_dict(saved["weights"])
    completed = {}
    start = perf_counter_ns()
    for name in DATASETS:
        grouped, counts = labeled_groups(targets(args.inputs, name), senses, blocked)
        pairs = prepare(encoder, ranker, grouped)
        completed[name] = {**counts, "surface": measure(pairs, 0., "surface"),
                           **{method: {cut: measure(pairs, cut, method) for cut in CUTS}
                              for method in ("single_link", "complete_link")}}
    selection = {method: max(CUTS, key=lambda cut: completed["S10amended"][method][cut]["f_half"])
                 for method in ("single_link", "complete_link")}
    atomic_json(args.output / "report.json", {
        "phase": "complete", "selected_threshold": selection, "results": completed,
        "time_seconds": (perf_counter_ns() - start) / 1e9, "checkpoint_sha256": file_sha256(args.checkpoint),
        "wic_sha256": file_sha256(args.wic), "input_sha256": FILES,
        "provenance": capture(("evaluation/concept_induction.py", "models/concept_context_encoder.py")),
    })


if __name__ == "__main__":
    main()
