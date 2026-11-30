"""Recheck real concept closures under a growing, reversible transaction history."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import random
from shutil import disk_usage
from time import monotonic, perf_counter_ns, sleep

from evaluation.concept_anchor_audit import ask, make_probes
from evaluation.concept_hypernym_graph import HYPERNYM, SOURCE, compile_graph, extract_taxonomy
from evaluation.concept_inventory import FILES, targets, wordnet
from evaluation.verify_mutable_graph import atomic_json, quantiles
from models.file_hash import file_sha256
from runtime.concept_memory import Binding, concept_anchor_candidates
from runtime.mutable_graph import Edit, MutableGraph


def prepare(directory, corpus, seed):
    required = ("wordnet-3.0.tar.gz", "ALLamended.data.xml", "ALLamended.gold.key.txt")
    for filename in required:
        if file_sha256(corpus / filename) != FILES[filename]:
            raise ValueError(f"frozen input differs for {filename}")
    data = targets(corpus, "ALLamended")
    dictionary, senses, _ = wordnet(corpus / "wordnet-3.0.tar.gz", {(row[1], row[2]) for row in data})
    taxonomy = extract_taxonomy(corpus / "wordnet-3.0.tar.gz")
    probes = make_probes(data, dictionary, senses, taxonomy, 160, seed)
    pending = {concept for probe in probes for concept in probe["candidates"]}
    universe = set()
    while pending:
        current = pending.pop()
        if current not in universe:
            pending.update(taxonomy[current][2])
            universe.add(current)
    with MutableGraph(directory / "graph.sqlite", page_shift=7) as graph:
        ids, count = compile_graph(graph, taxonomy, sorted(universe))
        vetted = []
        for probe in probes:
            answer, _, valid = ask(graph, taxonomy, ids, probe, probe["anchor"])
            if valid:
                vetted.append((probe, answer["candidates"]))
    if len(vetted) < 100:
        raise RuntimeError("not enough independently checkable concept paths")
    return taxonomy, ids, vetted, count


def check_edit(graph, taxonomy, ids, probe, expected, token, rng):
    anchor = probe["anchor"]
    chosen = probe["target"]
    parent = rng.choice(sorted(taxonomy[chosen][2]))
    graph.apply(token, (Edit(ids[chosen], HYPERNYM, ids[parent], SOURCE, False),))
    changed, _, valid = ask(graph, taxonomy, ids, probe, anchor, withheld=(chosen, parent))
    if not valid:
        raise AssertionError("anchor changed when only a taxonomy edge was edited")
    extra = token + "-support"
    graph.apply(extra, (Edit(ids[chosen], HYPERNYM, ids[parent], "independent", True),))
    restored, valid = ask_corroborated(graph, ids, taxonomy, probe, anchor, expected,
                                      [ids[chosen], HYPERNYM, ids[parent]])
    if not valid or (restored["candidates"] and restored["version"] == changed["version"]):
        raise AssertionError("independent support did not reintroduce the missing edge")
    graph.revoke(token + "-restore", token)
    graph.revoke(extra + "-restore", extra)
    result, _, valid = ask(graph, taxonomy, ids, probe, anchor)
    if not valid or result["candidates"] != expected:
        raise AssertionError("reversible edits failed to restore the exact witnessed paths")
    return changed["candidates"] != expected


def ask_corroborated(graph, ids, taxonomy, probe, anchor, expected, edited_edge):
    aliases, gloss, _ = taxonomy[anchor]
    result = concept_anchor_candidates(graph, Binding(probe["lemma"], probe["context"], "en", "noun"),
                                       (HYPERNYM,), Binding(aliases[0], gloss, "en", "noun"), repeat=True)
    for candidate in expected:
        candidate = {**candidate, "evidence": [
            {**step, "sources": ("independent",)} if step["edge"] == edited_edge else step
            for step in candidate["evidence"]]}
        if candidate not in result["candidates"]:
            return result, False
    return result, result["anchor"]["concept"] == ids[anchor] and len(result["candidates"]) == len(expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--seed", type=int, default=634579)
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error("provide a positive runtime")
    args.output.mkdir(parents=True, exist_ok=False)
    taxonomy, ids, checked, edges = prepare(args.output, args.inputs, args.seed)
    rng = random.Random(args.seed)
    path = args.output / "graph.sqlite"
    counts = Counter()
    moments = []
    start = monotonic()
    publish_at = start
    while True:
        with MutableGraph(path, page_shift=7) as graph:
            for _ in range(48):
                if disk_usage(path).free < 4 << 30:
                    raise RuntimeError("insufficient space for concept revisions")
                probe, expected = rng.choice(checked)
                began = perf_counter_ns()
                changed = check_edit(graph, taxonomy, ids, probe, expected, f"revision-{counts['cycles']}", rng)
                moments.append(perf_counter_ns() - began)
                counts.update(cycles=1, checked_paths=3, witnessed_change=int(changed))
                if monotonic() - start >= args.seconds:
                    break
                sleep(.75)
            integrity, = graph.db.execute("PRAGMA quick_check").fetchone()
            if integrity != "ok":
                raise RuntimeError("the concept store failed integrity checking")
            counts["reopens"] += 1
            version = graph.version(graph.db)
        now = monotonic()
        complete = now - start >= args.seconds
        if complete or now >= publish_at:
            atomic_json(args.output / "progress.json", {
                "phase": "complete" if complete else "running", "elapsed_seconds": now - start,
                "required_seconds": args.seconds, "seed": args.seed, "queries_sampled_from": len(checked),
                "concepts": len(ids), "initial_taxonomy_edges": edges, "version": version,
                "counts": dict(counts), "closed_database_bytes": path.stat().st_size,
                "available_disk_bytes": disk_usage(path).free, "recent_edit_cycle_latency": quantiles(moments),
                "updated_utc": datetime.now(timezone.utc).isoformat(),
            })
            moments.clear()
            publish_at = now + 60
        if complete:
            break


if __name__ == "__main__":
    main()
