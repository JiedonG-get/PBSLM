"""Audit exact taxonomic relations attached to concept IDs and multiple aliases."""

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import random
from tarfile import open as tar_open
from time import perf_counter_ns

from evaluation.concept_inventory import FILES, targets, wordnet
from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json, quantiles
from models.file_hash import file_sha256
from runtime.concept_memory import Binding, registration, resolve_concept
from runtime.graph_archive import export_archive, restore_archive
from runtime.mutable_graph import Edit, MutableGraph


HYPERNYM = 1
SOURCE = "wordnet3.0:noun-hypernym"


def extract_taxonomy(path):
    records = {}
    with tar_open(path, "r:gz") as archive:
        for line in archive.extractfile("WordNet-3.0/dict/data.noun"):
            if line.startswith(b" ") or b"|" not in line:
                continue
            detail, gloss = line.decode("ascii").split("|", 1)
            fields = detail.split()
            width = int(fields[3], 16)
            names = [fields[4 + index * 2].replace("_", " ") for index in range(width)]
            base = 4 + 2 * width
            count = int(fields[base])
            pointers = [fields[base + 1 + index * 4:base + 5 + index * 4] for index in range(count)]
            parents = {target for symbol, target, part, _ in pointers if symbol in ("@", "@i") and part == "n"}
            records[fields[0]] = (names, gloss.strip(), parents)
    return records


def ancestors(records, identity, withheld=None):
    found = set()
    pending = [identity]
    while pending:
        current = pending.pop()
        for parent in records[current][2]:
            if parent in found or (current, parent) == withheld:
                continue
            found.add(parent)
            pending.append(parent)
    return found


def select(records, inputs, maximum):
    examples = [row for row in targets(inputs, "ALLamended") if row[2] == "n"]
    _, keys, _ = wordnet(inputs / "wordnet-3.0.tar.gz", set())
    observed = defaultdict(set)
    for _, lemma, _, _, _, senses in examples:
        for key in senses:
            if key in keys and keys[key][0] == "n":
                observed[lemma].add(keys[key][1])
    alternatives = [tuple(sorted(values)) for _, values in sorted(observed.items()) if len(values) > 1]
    selected = sorted({offset for group in alternatives for offset in group})
    random.Random(703031).shuffle(selected)
    selected = selected[:maximum]
    universe = set(selected)
    for offset in selected:
        universe.update(ancestors(records, offset))
    return sorted(selected), sorted(universe), alternatives


def compile_graph(graph, records, universe):
    ids = {}
    waiting = []
    for offset in universe:
        names, gloss, _ = records[offset]
        identity, edits = registration(graph, f"wordnet3.0:n:{offset}", [("en", name) for name in names],
                                       examples=[("en", gloss)], part_of_speech="noun", source=SOURCE)
        ids[offset] = identity
        waiting.extend(edits)
        if len(waiting) >= 768:
            graph.apply(f"lexicon-{offset}", waiting)
            waiting.clear()
    if waiting:
        graph.apply("lexicon-final", waiting)
    edges = []
    for offset in universe:
        edges.extend(Edit(ids[offset], HYPERNYM, ids[parent], SOURCE, True) for parent in sorted(records[offset][2]))
    for i in range(0, len(edges), 768):
        graph.apply(f"hypernym-{i}", edges[i:i + 768])
    return ids, len(edges)


def audit(graph, records, offsets, ids):
    timings = []
    for identity in offsets:
        started = perf_counter_ns()
        query = graph.reason(ids[identity], (HYPERNYM,), transitive=True, remember=True, shared_proofs=True)
        timings.append(perf_counter_ns() - started)
        expected = sorted(ids[offset] for offset in ancestors(records, identity))
        assert query["complete"] and query["targets"] == expected
    return timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--concepts", type=int, default=256)
    args = parser.parse_args()
    if args.concepts < 1:
        parser.error("concept count must be positive")
    for filename in ("wordnet-3.0.tar.gz", "ALLamended.data.xml", "ALLamended.gold.key.txt"):
        if file_sha256(args.inputs / filename) != FILES[filename]:
            raise ValueError(f"wrong input hash for {filename}")
    args.output.mkdir(parents=True, exist_ok=False)
    taxonomy = extract_taxonomy(args.inputs / "wordnet-3.0.tar.gz")
    selected, universe, alternatives = select(taxonomy, args.inputs, args.concepts)
    database = args.output / "wordnet.sqlite"
    archive = args.output / "concepts.jsonl.gz"
    with MutableGraph(database, page_shift=7) as graph:
        ids, edges = compile_graph(graph, taxonomy, universe)
        first = audit(graph, taxonomy, selected, ids)
        alias_hits = alias_trials = 0
        with graph.snapshot() as view:
            for offset in selected:
                aliases, gloss, _ = taxonomy[offset]
                if len(aliases) < 2:
                    continue
                alias_trials += 1
                alias_hits += all(resolve_concept(view, Binding(alias, gloss, "en", "noun"))["concept"] == ids[offset]
                                  for alias in aliases[:2])
        changes = []
        for offset in selected:
            if len(changes) >= 24 or not taxonomy[offset][2]:
                break
            parent = min(taxonomy[offset][2])
            change = f"withdraw-{offset}"
            edited = graph.apply(change, (Edit(ids[offset], HYPERNYM, ids[parent], SOURCE, False),))
            result = graph.reason(ids[offset], (HYPERNYM,), transitive=True, remember=True, shared_proofs=True)
            assert result["targets"] == sorted(ids[key] for key in ancestors(taxonomy, offset, (offset, parent)))
            graph.revoke(f"revert-{offset}", change)
            assert graph.reason(ids[offset], (HYPERNYM,), transitive=True, shared_proofs=True)["targets"] == sorted(
                ids[key] for key in ancestors(taxonomy, offset))
            changes.append({"offset": offset, "invalidated_queries": edited["invalidated_queries"]})
        export_archive(graph, archive)
    replica = args.output / "restored.sqlite"
    restore_archive(archive, replica)
    with MutableGraph(replica, page_shift=7) as graph:
        audit(graph, taxonomy, selected, ids)
    (args.output / "restored.sqlite").unlink()
    frozen = {offset: ids[offset] for offset in universe}
    atomic_json(args.output / "concept-ids.json", frozen)
    atomic_json(args.output / "report.json", {
        "phase": "complete", "selected_roots": len(selected), "total_concepts": len(universe), "edges": edges,
        "exact_taxonomic_closures": len(selected), "closures_exact_after_restore": len(selected),
        "distinct_annotated_sense_sets": len(alternatives), "cross_alias_canonical_definition_trials": alias_trials,
        "cross_alias_canonical_definition_hits": alias_hits, "edits": changes, "query_latency": quantiles(first),
        "knowledge_bytes": database.stat().st_size, "archive_bytes": archive.stat().st_size,
        "archive_sha256": file_sha256(archive), "selected_ids_sha256": sha256(" ".join(selected).encode()).hexdigest(),
        "provenance": capture(("evaluation/concept_hypernym_graph.py", "runtime/concept_memory.py",
                               "runtime/mutable_graph.py")),
    })


if __name__ == "__main__":
    main()
