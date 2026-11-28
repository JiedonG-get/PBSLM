"""Measure path abstraction on Wikidata with held-out subjects and renamed entities."""

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import random
import zlib

from evaluation.provenance import capture
from models.duplex_lm import file_sha256
from models.relation_paths import RelationPaths
from training.train_duplex_text import write_json


PROGRAMS = (("P31", "P279"), ("P17", "P30"), ("P131", "P17"),
            ("P27", "P36"), ("P19", "P17"), ("P54", "P17"))
RELATIONS = tuple(sorted({relation for path in PROGRAMS for relation in path}))


def packed(value):
    return zlib.compress(json.dumps(value, separators=(",", ":"), ensure_ascii=True).encode(), level=9)


def load_graph(source):
    edges = defaultdict(set)
    with gzip.open(source, "rt", encoding="utf-8") as stream:
        for line in stream:
            subject, relation, target = line.split()
            if relation in RELATIONS:
                edges[subject, relation].add(target)
    names = tuple(sorted({subject for subject, _ in edges} | {value for values in edges.values() for value in values}))
    bindings = {name: index for index, name in enumerate(names)}
    relation_slots = {relation: index for index, relation in enumerate(RELATIONS)}
    graph = {(bindings[subject], relation_slots[relation]): tuple(sorted(bindings[value] for value in targets))
             for (subject, relation), targets in edges.items()}
    return graph, names, relation_slots


def without_relations(graph):
    edges = defaultdict(set)
    for (subject, _), values in graph.items():
        edges[subject, 0].update(values)
    return edges


def without_identity(graph, names, seed):
    names_by_slot = list(range(len(names)))
    random.Random(seed).shuffle(names_by_slot)
    mapping = tuple(f"entity-{position:08x}" for position in names_by_slot)
    renamed = {(mapping[subject], relation): tuple(mapping[value] for value in values)
               for (subject, relation), values in graph.items()}
    return renamed, mapping


def measure(predictions, targets):
    answered = sum(value is not None for value in predictions)
    correct = sum(value == target for value, target in zip(predictions, targets, strict=True) if value is not None)
    return {"questions": len(targets), "answered": answered, "correct": correct,
            "errors": answered - correct, "coverage": answered / len(targets),
            "exact_match": correct / len(targets)}


def evaluate_path(graph, names, slots, no_relations, renamed, mapping, path, seed, sample):
    path_slots = tuple(slots[relation] for relation in path)
    learner = RelationPaths(tuple(range(len(slots))), maximum_length=2)
    rng = random.Random(seed)
    order = list(range(len(names)))
    rng.shuffle(order)
    fitting = []
    testing = []
    missing = []
    for subject in order:
        target = learner.execute(graph, subject, path_slots)
        if not target:
            if len(missing) < sample:
                missing.append(subject)
        elif len(fitting) < 8:
            fitting.append((subject, target))
        elif len(testing) < sample:
            testing.append((subject, target))
        if len(missing) == sample and len(testing) == sample:
            break
    if len(fitting) < 8 or not testing or not missing:
        raise ValueError(f"insufficient path support in the declared source for {path}")
    for subject, target in fitting:
        learner.observe(graph, subject, target)
    lookup = dict(fitting)
    base = []
    collapsed = []
    renamed_agreement = 0
    prediction_rows = []
    targets = [target for _, target in testing]
    unlabelled_path = (0,) * len(path)
    for subject, target in testing:
        answer = learner.answer(graph, subject)
        base.append(answer)
        possible_without_roles = learner.execute(no_relations, subject, unlabelled_path)
        collapsed.append(possible_without_roles if len(possible_without_roles) == 1 else None)
        renamed_answer = learner.answer(renamed, mapping[subject])
        expected_renamed = None if answer is None else frozenset(mapping[value] for value in answer)
        renamed_agreement += renamed_answer == expected_renamed
        prediction_rows.append({"subject": names[subject], "target": sorted(names[value] for value in target),
                                "prediction": sorted(names[value] for value in answer) if answer else None,
                                "rename_equivariant": renamed_answer == expected_renamed,
                                "unlabelled_prediction": sorted(names[value] for value in collapsed[-1])
                                if collapsed[-1] else None})

    # These are newly confirmed synthetic corrections, with the original graph held fixed.
    exceptions = {}
    for subject, target in rng.sample(testing, max(1, len(testing) // 50)):
        exceptional = rng.randrange(len(names))
        while exceptional in target:
            exceptional = (exceptional + 1) % len(names)
        exceptions[subject] = frozenset((exceptional,))
    changed_targets = [exceptions.get(subject, target) for subject, target in testing]
    corrected = [exceptions.get(subject, answer) for (subject, _), answer in zip(testing, base, strict=True)]
    return {
        "path": path, "seed": seed, "fitting_examples": len(fitting),
        "remaining_programs": learner.candidates, "true_program_uniquely_identified": learner.candidates == (path_slots,),
        "unseen_entity_slots": measure(base, targets), "without_relation_labels": measure(collapsed, targets),
        "fitting_lookup": measure([lookup.get(subject) for subject, _ in testing], targets),
        "renamed_answers_equivariant": renamed_agreement,
        "no_recorded_target": {"questions": len(missing),
                               "answered": sum(learner.answer(graph, subject) is not None for subject in missing)},
        "confirmed_corrections": {
            "count": len(exceptions), "before": measure(base, changed_targets),
            "after": measure(corrected, changed_targets),
            "unchanged_other_answers": sum(before == after for (subject, _), before, after
                                           in zip(testing, base, corrected, strict=True) if subject not in exceptions),
            "residual_zlib_bytes": len(packed(sorted((subject, sorted(values)) for subject, values in exceptions.items()))),
        },
        "storage_bytes": {
            "abstract_program": len(learner.checkpoint()),
            "compressed_fitting_lookup": len(packed([(subject, sorted(values)) for subject, values in fitting])),
            "compressed_materialized_test_answers": len(packed([(subject, sorted(values)) for subject, values in testing])),
        },
    }, prediction_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample", type=int, default=512)
    parser.add_argument("--seed", type=int, default=6281093)
    args = parser.parse_args()
    if args.sample < 1:
        parser.error("a positive test sample is required")
    args.output.mkdir(parents=True, exist_ok=False)
    graph, names, slots = load_graph(args.source)
    no_relations = without_relations(graph)
    renamed, mapping = without_identity(graph, names, args.seed + 1)
    results = []
    predictions = args.output / "predictions.jsonl.gz"
    with gzip.open(predictions, "wt", encoding="utf-8") as stream:
        for index, path in enumerate(PROGRAMS):
            result, rows = evaluate_path(graph, names, slots, no_relations, renamed, mapping, path,
                                         args.seed + 2 + index, args.sample)
            results.append(result)
            for row in rows:
                stream.write(json.dumps({"path": path, **row}, separators=(",", ":")) + "\n")
    edge_rows = sorted((subject, relation, values) for (subject, relation), values in graph.items())
    write_json(args.output / "report.json", {
        "phase": "finished", "seed": args.seed, "source_sha256": file_sha256(args.source),
        "prediction_sha256": file_sha256(predictions), "neural_parameters": 0,
        "shared_knowledge": {"entity_slots": len(names), "relations": slots,
                             "edges": sum(len(values) for values in graph.values()),
                             "compressed_graph_bytes": len(packed(edge_rows)),
                             "compressed_entity_binding_bytes": len(packed(names)),
                             "compressed_relation_binding_bytes": len(packed(RELATIONS))},
        "selection": "Fixed relation paths; eight positive fit subjects and distinct shuffled test subjects stratified by path availability.",
        "scope": "Observed Wikidata edges and exact set reconstruction for given predicates; no natural-language interpretation or inference beyond observed edges.",
        "provenance": capture(("evaluation/relation_abstraction.py", "models/relation_paths.py")),
        "results": results,
    })


if __name__ == "__main__":
    main()
