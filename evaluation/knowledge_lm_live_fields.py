"""Replay byte-level generation from a versioned, source-backed graph."""

import argparse
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import json

import torch

from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json, check, quantiles
from models.file_hash import file_sha256
from runtime.knowledge_lm import generate_field_actions, read_facts
from runtime.knowledge_lm_cli import load_language_model
from runtime.mutable_graph import Edit, MutableGraph


def setup(graph, case):
    aliases = dict.fromkeys(value for fact in case["facts"] for value in fact)
    ids = dict(zip(aliases, graph.entity_ids(aliases), strict=True))
    edges = [tuple(ids[value] for value in triple) for triple in case["facts"]]
    addresses = tuple(edge[:2] for edge in edges)
    sources = [f"document-{case['document']}:sentences-" + ",".join(map(str, lines)) for lines in case["evidence"]]
    graph.apply("document", [Edit(*edge, source, True) for edge, source, valid in zip(
        edges, sources, case["active"], strict=True) if valid])
    expected = tuple(ids[case[key]] for key in ("subject", "predicate", "target"))
    return addresses, expected, sources[edges.index(expected)]


class ReviseAfterFirstTargetByte:
    def __init__(self, graph, change):
        self.graph = graph
        self.change = change
        self.pending = False
        self.updated_version = None

    @contextmanager
    def revision_fence(self, expected):
        with self.graph.revision_fence(expected) as valid:
            yield valid
        if self.pending and self.updated_version is None:
            self.updated_version = self.change()


def run(graph, model, case, *, change=False):
    addresses, expected, source = setup(graph, case)
    prompt = f"Which entity matches this record: {case['subject']} / {case['predicate']}?\n"

    def read():
        return read_facts(graph, addresses, focus=expected[:2])

    def update():
        alternate = graph.entity_id("mira sol")
        return graph.apply("new-target", (Edit(*expected, source, False),
                                         Edit(*expected[:2], alternate, "reviewed correction", True)))["version"]

    def decode(view):
        emitted = []

        def capture_byte(byte, revision, evidence):
            emitted.append({"byte": byte, "version": revision, "evidence": evidence})
            if isinstance(view, ReviseAfterFirstTargetByte) and evidence and evidence["field"] == 2:
                view.pending = True

        start = perf_counter_ns()
        result = generate_field_actions(view, model, prompt, read(), capture_byte)
        return result, emitted, perf_counter_ns() - start

    original, emissions, elapsed = decode(graph)
    check(original["status"] == "complete", "original generation was not complete")
    check(bytes(item["byte"] for item in emissions).decode() == original["text"], "delivery differs from generation")
    exact = original["text"] == case["answer"]
    proof = original["evidence"]
    exact_evidence = not case["absent"] and len(proof) == 3 and all(
        item["edge"] == expected and item["sources"] == (source,) and item["field"] == role
        for role, item in enumerate(proof))
    record = {"original": original, "expected": case["answer"], "exact": exact, "exact_evidence": exact_evidence,
              "unknown": case["absent"], "latency_ns": elapsed}
    if change:
        view = ReviseAfterFirstTargetByte(graph, update)
        stopped, partial, _ = decode(view)
        check(stopped["status"] == "revision_changed" and view.updated_version is not None, "revision did not cut delivery")
        check(len(partial) == stopped["bytes"] and all(item["version"] < view.updated_version for item in partial),
              "byte after the revision came from stale proposal")
        revised, events, _ = decode(graph)
        check(all(item["version"] == view.updated_version for item in events), "revised stream had the wrong version")
        graph.revoke("undo revision", "new-target")
        restored, _, _ = decode(graph)
        check(restored["text"] == original["text"] and restored["evidence"] == original["evidence"],
              "restoring knowledge changed the original stream")
        record.update(stopped=stopped, revised=revised, restored=restored, update_version=view.updated_version,
                      expected_revised=f"The record shows that {case['subject']} {case['predicate']} mira sol.")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    model, vocabulary = load_language_model(args.checkpoint, args.device)
    check(vocabulary is None, "a byte-level field action checkpoint is required")
    cases = json.loads(args.cases.read_bytes())
    results = []
    changes = 0
    for case in cases:
        with TemporaryDirectory(dir=args.output) as work, MutableGraph(Path(work) / "graph.sqlite") as graph:
            use_change = not case["absent"] and changes < 24 and len(case["target"].encode()) > 1
            results.append(run(graph, model, case, change=use_change))
            changes += int(use_change)
    counts = Counter()
    for row in results:
        counts.update(cases=1, exact=row["exact"], exact_evidence=row["exact_evidence"],
                      unknown=row["unknown"], correctly_refused=row["unknown"] and row["exact"])
        if "revised" in row:
            counts.update(byte_streams_interrupted=1, exact_restore=1,
                          correct_after_revision=row["revised"]["text"] == row["expected_revised"])
    atomic_json(args.output / "traces.json", results)
    atomic_json(args.output / "report.json", {"phase": "complete", "counts": dict(counts),
                "latency": quantiles([row["latency_ns"] for row in results]), "frozen_case_sha256": file_sha256(args.cases),
                "checkpoint_sha256": file_sha256(args.checkpoint), "trace_sha256": file_sha256(args.output / "traces.json"),
                "provenance": capture(("evaluation/knowledge_lm_live_fields.py", "runtime/knowledge_lm.py"))})


if __name__ == "__main__":
    main()
