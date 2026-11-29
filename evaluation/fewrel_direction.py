"""Audit supervised transfer of directed relation orientation on public FewRel sentences."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random

import torch

from evaluation.compare_graph_association_encoders import BGE_SHA256, FrozenTextEncoder
from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json, check
from models.file_hash import file_sha256


DATA_REVISION = "278a2315d2138810a379cd8d5718914dc56e2582"
DATA_SHA256 = {
    "pid2name.json": "eeedd25512a8e4c2bc06b78009836d27de81807bcba6ed929debd5cd713c07ea",
    "train_wiki.json": "8e9e58a05d559be773cbe18a8d4a16ba17e6d397663f9f05a056f894a94b92c1",
    "val_wiki.json": "76bb44c2485b6faed358a3ce040eadafcc8a8835245cd7e6afc1bef672d4a0bf",
}
SYMMETRIC = {"P26", "P3373", "P460"}


def identity(example):
    sentence = " ".join(example["tokens"]).casefold()
    pair = tuple(sorted((example["h"][1], example["t"][1])))
    return sentence, pair


def relation_partition(source, seed):
    keys = sorted(set(source) - SYMMETRIC)
    random.Random(seed).shuffle(keys)
    return set(keys[10:]), set(keys[:10])


def choose(source, relations, per_relation, seed, *, excluded_text=(), excluded_pairs=()):
    selected = []
    seen = set()
    for relation in sorted(relations):
        indices = list(range(len(source[relation])))
        random.Random(f"{seed}:{relation}").shuffle(indices)
        count = 0
        for index in indices:
            example = source[relation][index]
            sentence, pair = identity(example)
            start, other = map(lambda role: set(example[role][2][0]), ("h", "t"))
            if sentence in excluded_text or pair in excluded_pairs or pair[0] == pair[1] or start & other:
                continue
            unique_key = relation, sentence, pair
            if unique_key in seen:
                continue
            seen.add(unique_key)
            selected.append((relation, index, example))
            count += 1
            if count == per_relation:
                break
        check(count == per_relation, f"not enough eligible examples for {relation}")
    return selected


def prompt(example, property_name, reverse, *, mask_names):
    head, tail = ("t", "h") if reverse else ("h", "t")
    insertions = {}
    skipped = set()
    for role, label in ((head, "SUBJECT"), (tail, "OBJECT")):
        indices = sorted(example[role][2][0])
        first, last = indices[0], indices[-1]
        insertions[first] = f"[{label}]"
        insertions[last + .5] = f"[/{label}]"
        if mask_names:
            insertions[first] += " entity"
            skipped.update(indices)
    tokens = []
    for index, word in enumerate(example["tokens"]):
        if index in insertions:
            tokens.append(insertions[index])
        if index not in skipped:
            tokens.append(word)
        if index + .5 in insertions:
            tokens.append(insertions[index + .5])
    return " ".join(tokens), f"Relation from subject to object: {property_name}."


def contrasts(encoder, selected, properties, *, mask_names):
    rows = [(prompt(example, properties[relation][0], reverse, mask_names=mask_names),)
            for relation, _, example in selected for reverse in (False, True)]
    values = encoder.matrix(rows).reshape(len(selected), 2, -1)
    return values[:, 0] - values[:, 1]


def fit(train, validation, seed):
    generator = torch.Generator().manual_seed(seed)
    classifier = torch.nn.Linear(train.shape[-1], 1, bias=False)
    torch.nn.init.zeros_(classifier.weight)
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=.004, weight_decay=.01)
    best = None
    best_count = -1
    for _ in range(16):
        for indices in torch.randperm(len(train), generator=generator).split(128):
            loss = torch.nn.functional.softplus(-classifier(train[indices])).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.inference_mode():
            correct = int((classifier(validation) > 0).sum())
        if correct > best_count:
            best_count = correct
            best = classifier.weight.detach().clone()
    with torch.no_grad():
        classifier.weight.copy_(best)
    return classifier


def audit(selected, margins):
    groups = {}
    decisions = []
    for (relation, index, example), margin in zip(selected, margins, strict=True):
        first_h = min(example["h"][2][0]) < min(example["t"][2][0])
        decision = {"relation": relation, "source_index": index, "first_mention_correct": first_h, "margin": margin}
        decisions.append(decision)
        counts = groups.setdefault(relation, Counter())
        counts.update(all=1, correct=int(margin > 0), ties=int(margin == 0), head_first_correct=int(first_h))
    totals = Counter()
    for counts in groups.values():
        totals.update(counts)
    return {"counts": dict(totals), "by_relation": groups}, decisions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=660731)
    args = parser.parse_args()
    torch.set_num_threads(4)
    for name, expected in DATA_SHA256.items():
        check(file_sha256(args.data / name) == expected, f"FewRel data hash differs for {name}")
    check(file_sha256(args.encoder / "model.safetensors") == BGE_SHA256, "BGE checkpoint hash differs")
    training = json.loads((args.data / "train_wiki.json").read_text())
    holdout = json.loads((args.data / "val_wiki.json").read_text())
    properties = json.loads((args.data / "pid2name.json").read_text())
    fitting_relations, selection_relations = relation_partition(training, args.seed)
    test_relations = set(holdout) - SYMMETRIC
    check(not (fitting_relations | selection_relations) & test_relations, "held-out properties leak into fitting")
    test = choose(holdout, test_relations, 60, args.seed)
    test_texts, test_pairs = map(set, zip(*(identity(row[2]) for row in test), strict=True))
    selection = choose(training, selection_relations, 40, args.seed + 1, excluded_text=test_texts, excluded_pairs=test_pairs)
    selection_texts, selection_pairs = map(set, zip(*(identity(row[2]) for row in selection), strict=True))
    fit_rows = choose(training, fitting_relations, 32, args.seed + 2,
                      excluded_text=test_texts | selection_texts, excluded_pairs=test_pairs | selection_pairs)
    args.output.mkdir(parents=True, exist_ok=False)
    encoder = FrozenTextEncoder(args.encoder)
    reports, predictions = {}, {}
    for name, mask in (("known_names", False), ("masked_names", True)):
        train = contrasts(encoder, fit_rows, properties, mask_names=mask)
        validation = contrasts(encoder, selection, properties, mask_names=mask)
        classifier = fit(train, validation, args.seed)
        with torch.inference_mode():
            val_margins = classifier(validation).flatten().tolist()
            test_margins = classifier(contrasts(encoder, test, properties, mask_names=mask)).flatten().tolist()
        reports[name] = {"selection": audit(selection, val_margins)[0]}
        reports[name]["heldout"], predictions[name] = audit(test, test_margins)
        torch.save(classifier.state_dict(), args.output / f"{name}.pt")
        encoder.vectors.clear()
    manifest = {"fit": [(r, i) for r, i, _ in fit_rows], "selection": [(r, i) for r, i, _ in selection],
                "heldout": [(r, i) for r, i, _ in test]}
    sample_sha256 = sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    atomic_json(args.output / "examples.json", manifest)
    atomic_json(args.output / "predictions.json", predictions)
    atomic_json(args.output / "report.json", {
        "phase": "complete", "seed": args.seed, "dataset_revision": DATA_REVISION, "dataset_sha256": DATA_SHA256,
        "excluded_symmetric_relations": sorted(SYMMETRIC), "selection_sha256": sample_sha256,
        "prediction_sha256": file_sha256(args.output / "predictions.json"),
        "encoder_weights_sha256": BGE_SHA256,
        "encoder_parameters": sum(parameter.numel() for parameter in encoder.model.parameters()),
        "head_parameters": sum(parameter.numel() for parameter in classifier.parameters()),
        "examples": {name: len(rows) for name, rows in manifest.items()}, "results": reports,
        "provenance": capture(("evaluation/fewrel_direction.py", "evaluation/compare_graph_association_encoders.py")),
    })


if __name__ == "__main__":
    main()
