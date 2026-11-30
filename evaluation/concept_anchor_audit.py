"""Measure concept disambiguation conditioned on supplied relation evidence."""

import argparse
from collections import Counter
from math import log2
from pathlib import Path
import random
from time import perf_counter_ns

from evaluation.concept_hypernym_graph import HYPERNYM, SOURCE, ancestors, compile_graph, extract_taxonomy
from evaluation.concept_inventory import FILES, targets, wordnet
from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json, quantiles
from models.file_hash import file_sha256
from runtime.concept_memory import Binding, concept_anchor_candidates
from runtime.mutable_graph import Edit, MutableGraph


def make_probes(rows, dictionary, labels, taxonomy, limit, seed):
    rng = random.Random(seed)
    picked = list(rows)
    rng.shuffle(picked)
    result = []
    for identifier, lemma, pos, tokens, _, gold in picked:
        if pos != "n":
            continue
        acceptable = {labels[label] for label in gold if label in labels}
        candidate_offsets = {sense[1] for _, _, sense in dictionary[lemma, pos]}
        if len(acceptable) != 1 or len(candidate_offsets) < 2:
            continue
        (_, correct), = acceptable
        if correct not in candidate_offsets:
            continue
        true_ancestors = ancestors(taxonomy, correct)
        possible = sorted(target for target in true_ancestors if target not in candidate_offsets)
        if not possible:
            continue
        known = rng.choice(possible)
        alternate_ancestors = set().union(*(ancestors(taxonomy, item) for item in candidate_offsets - {correct}))
        contrary = sorted(alternate_ancestors - true_ancestors - candidate_offsets)
        result.append({"id": identifier, "lemma": lemma.replace("_", " "), "context": " ".join(tokens),
                       "candidates": sorted(candidate_offsets), "target": correct, "anchor": known,
                       "contrary": rng.choice(contrary) if contrary else None})
        if len(result) >= limit:
            break
    return result


def ask(graph, taxonomy, ids, probe, offset, *, withheld=None):
    alias, gloss, _ = taxonomy[offset]
    now = perf_counter_ns()
    result = concept_anchor_candidates(graph, Binding(probe["lemma"], probe["context"], "en", "noun"),
                                       (HYPERNYM,), Binding(alias[0], gloss, "en", "noun"), repeat=True)
    elapsed = perf_counter_ns() - now
    if result["anchor"]["concept"] != ids[offset]:
        return result, elapsed, False
    known = {ids[entry] for entry in probe["candidates"] if offset in ancestors(taxonomy, entry, withheld)}
    actual = {candidate["concept"] for candidate in result["candidates"]}
    assert known == actual
    for candidate in result["candidates"]:
        witness = candidate["evidence"]
        assert witness[0]["edge"][0] == candidate["concept"]
        assert witness[-1]["edge"][2] == ids[offset]
        assert all(row["sources"] == (SOURCE,) for row in witness)
        assert all(left["edge"][2] == right["edge"][0] for left, right in zip(witness, witness[1:]))
    return result, elapsed, True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--examples", type=int, default=128)
    parser.add_argument("--seed", type=int, default=541399)
    args = parser.parse_args()
    if not 1 <= args.examples <= 512:
        parser.error("provide between one and 512 examples")
    for filename in ("wordnet-3.0.tar.gz", "ALLamended.data.xml", "ALLamended.gold.key.txt"):
        if file_sha256(args.inputs / filename) != FILES[filename]:
            raise ValueError(f"invalid input hash for {filename}")
    args.output.mkdir(parents=True, exist_ok=False)
    data = targets(args.inputs, "ALLamended")
    dictionary, key_senses, _ = wordnet(args.inputs / "wordnet-3.0.tar.gz", {(row[1], row[2]) for row in data})
    taxonomy = extract_taxonomy(args.inputs / "wordnet-3.0.tar.gz")
    probes = make_probes(data, dictionary, key_senses, taxonomy, args.examples, args.seed)
    roots = {concept for probe in probes for concept in probe["candidates"]}
    universe = roots | set().union(*(ancestors(taxonomy, root) for root in roots))
    counts = Counter()
    times = []
    eliminated_bits = []
    traces = []
    path = args.output / "graph.sqlite"
    with MutableGraph(path, page_shift=7) as graph:
        ids, edges = compile_graph(graph, taxonomy, sorted(universe))
        for index, probe in enumerate(probes):
            answer, elapsed, exact = ask(graph, taxonomy, ids, probe, probe["anchor"])
            times.append(elapsed)
            candidates = {record["concept"] for record in answer["candidates"]}
            actual = ids[probe["target"]]
            counts.update(requests=1, anchor_correct=exact, unique_witness=exact and len(candidates) == 1,
                          gold_in_witness=exact and actual in candidates)
            if exact and candidates:
                eliminated_bits.append(log2(len(answer["binding"]["candidates"])) - log2(len(candidates)))
            row = {"id": probe["id"], "expected": actual, "answer": answer}
            if probe["contrary"]:
                wrong, _, wrong_exact = ask(graph, taxonomy, ids, probe, probe["contrary"])
                other_candidates = {item["concept"] for item in wrong["candidates"]}
                counts.update(contrary_tests=1, contrary_anchor_correct=wrong_exact,
                              wrong_unique_witness=wrong_exact and len(other_candidates) == 1)
                if wrong_exact:
                    assert actual not in other_candidates
                row["contrary"] = wrong
            if exact and index < 24:
                child = probe["target"]
                parent = min(taxonomy[child][2])
                graph.apply(f"withdraw-{index}", (Edit(ids[child], HYPERNYM, ids[parent], SOURCE, False),))
                removed, _, verified = ask(graph, taxonomy, ids, probe, probe["anchor"], withheld=(child, parent))
                assert verified
                graph.revoke(f"undo-{index}", f"withdraw-{index}")
                restored, _, verified = ask(graph, taxonomy, ids, probe, probe["anchor"])
                assert verified and restored["candidates"] == answer["candidates"]
                counts["withdrawal_and_restore"] += 1
                row.update(removed=removed, restored=restored)
            traces.append(row)
    atomic_json(args.output / "traces.json", traces)
    atomic_json(args.output / "report.json", {"phase": "complete", "seed": args.seed, "counts": dict(counts),
                "graph_concepts": len(universe), "graph_relations": edges, "storage_bytes": path.stat().st_size,
                "mean_log2_candidate_reduction": sum(eliminated_bits) / len(eliminated_bits),
                "latency": quantiles(times),
                "trace_sha256": file_sha256(args.output / "traces.json"),
                "anchor_source": "controlled probe constructed using annotated senses and WordNet ancestry",
                "provenance": capture(("evaluation/concept_anchor_audit.py", "runtime/concept_memory.py"))})


if __name__ == "__main__":
    main()
