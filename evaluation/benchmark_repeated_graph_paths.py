"""Compare repeated predicate sequences with independent set composition."""

import argparse
from collections import Counter
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from time import perf_counter

from evaluation.provenance import capture
from evaluation.verify_mutable_graph import Reference, atomic_json, check
from runtime.mutable_graph import BASE_SOURCE, Edit, MutableGraph


def reference_targets(reference, start, relations):
    reached = set(reference.path(start, relations))
    while True:
        expanded = reached | {target for subject in reached for target in reference.path(subject, relations)}
        if expanded == reached:
            return sorted(reached)
        reached = expanded


def check_repeated(graph, reference, start, relations, counts):
    result = graph.reason(start, relations, repeat=True, shared_proofs=True, remember=True)
    expected = reference_targets(reference, start, relations)
    check(result["complete"] and result["targets"] == expected, "repeated composition differs from set reference")
    paths = []
    for index, (parent, head, relation, target) in enumerate(result["proof_nodes"]):
        check(-1 <= parent < index, "shared evidence has an invalid predecessor")
        previous, depth = paths[parent] if parent >= 0 else (start, 0)
        check(previous == head and relation == relations[depth % len(relations)], "witness uses an incorrect phase")
        check(target in reference.row(head, relation), "witness uses an inactive edge")
        paths.append((target, depth + 1))
    check(len(result["proof_roots"]) == len(expected), "one witness per expected endpoint is required")
    for target, pointer in zip(expected, result["proof_roots"], strict=True):
        check(pointer >= 0 and paths[pointer][0] == target and paths[pointer][1] % len(relations) == 0,
              "witness does not end at the expected node and phase")
    cached = graph.reason(start, relations, repeat=True, shared_proofs=True)
    check(cached == {**result, "cache_hit": True}, "cache failed to preserve repeated-path proof")
    counts.update(queries=1, witnesses=len(expected), cache_hits_after_write=int(result["cache_hit"]))


def run(root, seed, steps):
    rng = random.Random(seed)
    subjects = tuple(1 + 71 * index for index in range(24))
    base = {(subject, relation): (rng.choice(subjects),)
            for subject in subjects for relation in (1, 2, 3) if rng.random() < .8}
    reference = Reference(base)
    counts = Counter()
    with TemporaryDirectory(dir=root) as temporary:
        path = Path(temporary) / "graph.sqlite"
        for part in range(2):
            with MutableGraph(path, base=base, base_identity=f"repeated-path-{seed}", page_shift=8) as graph:
                for index in range(part * steps // 2, (part + 1) * steps // 2):
                    token = f"step-{index}"
                    if index % 4 == 3:
                        edit = f"step-{index - 3}"
                        graph.revoke(token, edit)
                        reference.revoked.add(edit)
                        counts["revocations"] += 1
                    else:
                        subject = rng.choice(subjects)
                        relation = rng.randrange(1, 4)
                        target = rng.choice(base.get((subject, relation), subjects)) if index % 2 == 0 else rng.choice(subjects)
                        batch = (Edit(subject, relation, target, BASE_SOURCE, index % 2 == 1),)
                        graph.apply(token, batch)
                        reference.history[token] = batch
                        counts["writes"] += 1
                    for size in (2, 3, 4):
                        relations = (1, 2, 3, 2)[:size]
                        check_repeated(graph, reference, subjects[0], relations, counts)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=32)
    parser.add_argument("--seed", type=int, default=440981)
    parser.add_argument("--steps", type=int, default=80)
    args = parser.parse_args()
    if args.seeds < 1 or args.steps < 4 or args.steps % 2:
        parser.error("provide a positive seed count and an even step count of at least four")
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    totals = Counter()
    for seed in range(args.seed, args.seed + args.seeds):
        totals.update(run(args.output, seed, args.steps))
    atomic_json(args.output / "report.json", {"phase": "complete", "first_seed": args.seed,
                "seeds": args.seeds, "steps_per_seed": args.steps, "counts": dict(totals),
                "elapsed_seconds": perf_counter() - started,
                "provenance": capture(("evaluation/benchmark_repeated_graph_paths.py",
                                       "evaluation/verify_mutable_graph.py", "runtime/mutable_graph.py"))})


if __name__ == "__main__":
    main()
