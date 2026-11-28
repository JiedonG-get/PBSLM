"""Measure how confirmed graph edits propagate through a learned two-hop query."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from evaluation.provenance import capture
from models.file_hash import file_sha256
from models.graph_codes import GraphCodes
from runtime.online_learning import Feedback, OnlineLearningSession
from runtime.relation_path_memory import RelationPathMemory, edge_slot, relation_slot
from training.train_duplex_text import write_json


RELATIONS = (19, 17, 31, 131, 279)
PREDICATE_MASK = (1 << 20) - 1


def subjects(graph):
    by_location = defaultdict(list)
    keys = graph.keys[(graph.keys & PREDICATE_MASK) == 19]
    rng = np.random.default_rng(614350)
    chosen = rng.choice(keys, size=min(len(keys), 12_000), replace=False)
    for key in chosen:
        head = int(key) >> 20
        locations = graph.answer(head, 19)
        if len(locations) == 1:
            location = locations[0]
            countries = graph.answer(location, 17)
            if countries is not None and len(countries) == 1:
                by_location[location].append((f"Q{head}", [f"Q{countries[0]}"]))
    if len(by_location) < 16:
        raise ValueError("the source has too few independently bound locations")
    ranked = sorted(by_location, key=lambda location: (-len(by_location[location]), location))
    correction_sites = ranked[:8]
    examples = [by_location[location][0] for location in ranked[-8:]]
    dependent = {location: by_location[location] for location in correction_sites}
    neighbors = {head: target for location in ranked[8:-8] for head, target in by_location[location]}
    return examples, dependent, dict(list(neighbors.items())[:1024])


def baseline(ledger, queries):
    return {q: ledger.generate([], question=q)[1]["entities"] for q in queries}


def run(exact, packed, output):
    fitting, dependent, unaffected = subjects(exact)
    expected = {head: value for group in dependent.values() for head, value in group}
    adapter = RelationPathMemory(packed, None, RELATIONS)
    database = output / "feedback.sqlite3"
    ledger = OnlineLearningSession(adapter, database, capacity=32)
    try:
        for index, (query, target) in enumerate(fitting):
            ledger.apply(Feedback(f"example-{index}", relation_slot(query), query, json.dumps(target),
                                  "verified-wikidata-two-column-join"))
        if baseline(ledger, expected) != expected or baseline(ledger, unaffected) != unaffected:
            raise RuntimeError("the induced relation program did not learn the baseline")
        events = []
        replacement = {}
        for index, (location, group) in enumerate(dependent.items()):
            identifier = f"Q{(1 << 32) - index - 1}"
            subject = f"Q{location}"
            event_id = f"counterfactual-edge-{index}"
            changes = [identifier] if index % 2 == 0 else []
            feedback = Feedback(event_id, edge_slot(subject, 17), subject, json.dumps(changes),
                                "simulated-confirmed-correction")
            started = perf_counter()
            receipt = ledger.apply(feedback)
            events.append({"event": event_id, "subject": subject, "dependents": len(group),
                           "operation": "replace" if changes else "remove",
                           "transaction_seconds": perf_counter() - started,
                           "version": receipt["version"], "snapshot_sha256": receipt["adapter_sha256"]})
            for head, _ in group:
                replacement[head] = changes
        if baseline(ledger, expected) != replacement or baseline(ledger, unaffected) != unaffected:
            raise RuntimeError("edge corrections were not propagated or affected an unrelated query")
    finally:
        ledger.close()
    ledger = OnlineLearningSession(RelationPathMemory(packed, None, RELATIONS), database, capacity=32)
    try:
        if baseline(ledger, expected) != replacement:
            raise RuntimeError("edge changes did not survive reopen")
        for event in reversed(events):
            ledger.revoke(f"undo-{event['event']}", target_id=event["event"], source="simulated-rollback")
        if baseline(ledger, expected) != expected or baseline(ledger, unaffected) != unaffected:
            raise RuntimeError("edge changes did not roll back exactly")
        write_json(output / "journal.json", ledger.audit())
    finally:
        ledger.close()
    write_json(output / "report.json", {
        "phase": "finished", "source_triples": packed.manifest["triples"],
        "knowledge_bytes": sum((packed.directory / filename).stat().st_size for filename in packed.deployment_files),
        "knowledge_manifest_sha256": file_sha256(packed.directory / "manifest.json"),
        "neural_parameters": 0, "gpu_bytes": 0, "fitting_examples": len(fitting), "edge_updates": events,
        "changed_dependent_answers": len(replacement),
        "removed_paths_abstained": sum(not values for values in replacement.values()),
        "unaffected_queries": len(unaffected), "reopened_exact": True, "rollback_exact": True,
        "audit_bytes": database.stat().st_size, "audit_sha256": file_sha256(database),
        "provenance": capture(("evaluation/graph_edge_updates.py", "runtime/relation_path_memory.py",
                               "models/graph_codes.py", "models/relation_paths.py")),
        "scope": "One induced relation path over explicit graph IDs. Confirmed edge changes are counterfactual fixtures.",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exact", required=True, type=Path)
    parser.add_argument("--packed", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with GraphCodes(args.exact, exact_membership=True) as exact, GraphCodes(args.packed, packed_exact=True) as packed:
        if exact.manifest["files"]["triples.tsv.gz"] != packed.manifest["files"]["triples.tsv.gz"]:
            raise ValueError("exact and packed banks must represent the same source")
        run(exact, packed, args.output)


if __name__ == "__main__":
    main()
