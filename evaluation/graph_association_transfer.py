"""Transfer relation programs between independent sets of annotated documents."""

import argparse
from collections import Counter, defaultdict
import gzip
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import torch

from evaluation.graph_relation_contextual import score
from evaluation.graph_relation_documents import annotations, choose_chain, load_splits
from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json, check, quantiles
from models.file_hash import file_sha256
from models.graph_relation_encoder import ContextRelationModel
from runtime.graph_association import AssociationExample, PathProgram, association
from runtime.mutable_graph import Edit, MutableGraph


def adjacency(gold):
    neighbors = defaultdict(lambda: defaultdict(set))
    for head, relation, tail in sorted(gold):
        neighbors[head][relation].add(tail)
    return neighbors


def demonstrators(documents, relations):
    examples = defaultdict(list)
    evidence_docs = {}
    for index, doc in documents:
        gold = annotations(doc, relations)
        neighbors = adjacency(gold)
        for subject, first_hops in list(neighbors.items()):
            answers = defaultdict(set)
            for predicate, middle_set in first_hops.items():
                for middle in middle_set:
                    for second, targets in neighbors.get(middle, {}).items():
                        answers[predicate, second].update(targets)
            uniquely_identified = defaultdict(list)
            for path, targets in answers.items():
                if len(targets) == 1:
                    uniquely_identified[next(iter(targets))].append(path)
            for target, paths in uniquely_identified.items():
                if len(paths) != 1 or any(targets == {target} for targets in first_hops.values()):
                    continue
                path, = paths
                if path[0] == path[1]:
                    continue
                if not any(gold[(subject, path[0], middle)] and gold[(middle, path[1], target)]
                           for middle in first_hops[path[0]]
                           if target in neighbors.get(middle, {}).get(path[1], ())):
                    continue
                if not examples[path]:
                    examples[path].append((index, subject, target))
                    evidence_docs[index] = gold
    return dict(examples), evidence_docs


def offset(document, *, demonstration=False):
    return ((1 << 28) if demonstration else 0) + (document + 1) * (1 << 14)


def add_document(graph, index, gold, *, demonstration):
    base = offset(index, demonstration=demonstration)
    edits = [Edit(base + head, relation, base + tail, f"{'dev' if demonstration else 'test'}:{index}:{line}", True)
             for (head, relation, tail), lines in sorted(gold.items()) for line in sorted(lines or {-1})]
    if edits:
        graph.apply(f"{'dev' if demonstration else 'test'}-{index}", edits)


def verify_correction(graph, index, start, path, target, baseline, programs, demonstration):
    replacement = offset(index) + 12000
    with graph.snapshot() as view:
        middles = view.row(start, path[0])
        affected = [(middle, view.sources(middle, path[1], target)) for middle in middles]
    withdrawals = [Edit(middle, path[1], target, source, False)
                   for middle, sources in affected for source in sources]
    first = withdrawals[0].subject
    confirmation = Edit(first, path[1], replacement, "verified-revision", True)
    update = graph.apply(f"replace-{index}", [*withdrawals, confirmation])
    changed = association(graph, start, programs, examples=(demonstration,))
    check(changed["version"] == update["version"] and changed["target"] == replacement,
          "the association did not use its latest edge revision")
    competition = Edit(first, path[1], target, "competing-observation", True)
    graph.apply(f"compete-{index}", [competition])
    conflicted = association(graph, start, programs, examples=(demonstration,))
    check(conflicted["status"] == "conflict", "a competing relation did not cause abstention")
    graph.revoke(f"withdraw-competition-{index}", f"compete-{index}")
    graph.revoke(f"withdraw-replacement-{index}", f"replace-{index}")
    restored = association(graph, start, programs, examples=(demonstration,))
    check(restored["version"] > changed["version"] and restored["target"] == target
          and restored["alternatives"] == baseline["alternatives"], "revocation failed to recover the exact association")
    return {"changed": changed, "conflict": conflicted, "restored": restored}


def audit(graph, docs, scores, relations, examples, seed, cutoff, *, verified):
    programs = tuple(PathProgram(path) for length in (1, 2) for path in product(relations, repeat=length))
    counts = Counter()
    traces, timings = [], []
    for (index, _), (gold, predictions) in zip(docs, scores, strict=True):
        case = choose_chain(gold, relations, seed, index, 2)
        if case is None:
            continue
        start, path, target, _ = case
        counts["eligible_documents"] += 1
        if path not in examples:
            counts["no_demonstration"] += 1
            continue
        (example_doc, example_start, example_target), = examples[path]
        demonstration_offset = offset(example_doc, demonstration=True)
        demonstration = AssociationExample(demonstration_offset + example_start, (demonstration_offset + example_target,))
        current = gold if verified else {edge: {sentence} for edge, (probability, sentence) in predictions.items()
                                         if probability >= cutoff}
        add_document(graph, index, current, demonstration=False)
        base = offset(index)
        started = perf_counter_ns()
        outcome = association(graph, base + start, programs, examples=(demonstration,))
        timings.append(perf_counter_ns() - started)
        mutation_trace = None
        counts["evaluated"] += 1
        counts[f"status_{outcome['status']}"] += 1
        if outcome["status"] == "answered":
            counts["answered"] += 1
            candidate, = outcome["alternatives"]
            chain, = candidate["proofs"]
            check(tuple(candidate["relations"]) == path, "induction chose the wrong path for its verified demonstration")
            witness = all(any(int(source.rsplit(":", 1)[1]) in gold.get(
                (step["edge"][0] - base, step["edge"][1], step["edge"][2] - base), ()) for source in step["sources"])
                          for step in chain)
            correct = outcome["target"] == base + target
            counts.update(correct=int(correct), false_answers=int(not correct), complete_evidence=int(correct and witness))
            if verified and correct and witness:
                mutation_trace = verify_correction(graph, index, base + start, path, base + target, outcome,
                                                   programs, demonstration)
                counts["verified_edit_conflict_restore"] += 1
        traces.append({"test_document": index, "demonstration": [example_doc, example_start, example_target],
                       "expected": base + target, "result": outcome, "mutation_trace": mutation_trace})
    return {**counts, "latency": quantiles(timings) if timings else {},
            "answer_coverage": counts["answered"] / max(counts["eligible_documents"], 1)}, traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--baseline-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    baseline = json.loads(args.baseline_report.read_bytes())
    seed, relations = baseline["seed"], baseline["relations"]
    partitions = load_splits(args.data, baseline["document_counts"], seed)
    args.output.mkdir(parents=True, exist_ok=False)
    ids = args.output / "partitions.json"
    atomic_json(ids, {name: [index for index, _ in docs] for name, docs in partitions.items()})
    check(file_sha256(ids) == baseline["partitions_sha256"], "document partition differs")
    examples, gold = demonstrators(partitions["dev"], relations)
    runtime, cutoff = ContextRelationModel.load(args.checkpoint, args.encoder, args.device)
    test, _ = score(runtime.encoder, runtime.classifier, partitions["test"])
    results, traces = {}, {}
    for setting, verified in (("verified_edges", True), ("proposed_edges", False)):
        with TemporaryDirectory(dir=args.output) as work:
            database = Path(work) / "transfer.sqlite"
            with MutableGraph(database, page_shift=7) as graph:
                for index, facts in gold.items():
                    add_document(graph, index, facts, demonstration=True)
                results[setting], traces[setting] = audit(graph, partitions["test"], test, relations,
                                                         examples, seed, cutoff, verified=verified)
            results[setting]["database_bytes"] = database.stat().st_size
    trace_file = args.output / "traces.json.gz"
    with gzip.GzipFile(filename=str(trace_file), mode="wb", mtime=0) as stream:
        stream.write(json.dumps(traces, separators=(",", ":")).encode())
    atomic_json(args.output / "report.json", {
        "phase": "complete", "programs": len(relations) + len(relations) ** 2, "demonstrated_programs": len(examples),
        "demonstration_documents": len(gold), "development_documents": len(partitions["dev"]),
        "test_documents": len(partitions["test"]), "threshold": cutoff, "results": results,
        "checkpoint_sha256": file_sha256(args.checkpoint), "trace_sha256": file_sha256(trace_file),
        "provenance": capture(("evaluation/graph_association_transfer.py", "runtime/graph_association.py")),
    })


if __name__ == "__main__":
    main()
