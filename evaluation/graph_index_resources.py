"""Compare the resident memory of exact Wikidata indexes across corpus scales."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import random
import subprocess
from time import perf_counter, perf_counter_ns

from evaluation.graph_storage_rss import peak_rss
from models.file_hash import file_sha256
from models.graph_codes import GraphCodes


PREDICATE_MASK = (1 << 20) - 1


def sample(args):
    rng = random.Random(8814913)
    with GraphCodes(args.graph, exact_membership=True) as graph:
        if len(graph.keys) < args.queries:
            raise ValueError("sample size exceeds known addresses")
        sampled = [int(graph.keys[index]) for index in rng.sample(range(len(graph.keys)), args.queries)]
        known = [(key >> 20, key & PREDICATE_MASK) for key in sampled]
        questions = [(subject, predicate, graph.answer(subject, predicate)) for subject, predicate in known]
        if any(answer is None for _, _, answer in questions):
            raise ValueError("a known sampled key has no reference objects")
        unknown = set()
        for _ in range(args.queries * 8):
            subject = rng.randrange(1, 100_000_000)
            predicate = rng.choice(known)[1]
            if graph.answer(subject, predicate) is None:
                unknown.add((subject, predicate))
            if len(unknown) == args.queries:
                break
        if len(unknown) != args.queries:
            raise ValueError("not enough missing addresses")
        questions.extend((subject, predicate, None) for subject, predicate in sorted(unknown))
        rng.shuffle(questions)
        result = {"source": graph.manifest["files"]["triples.tsv.gz"]["sha256"], "queries": questions}
    with gzip.open(args.output, "xt", encoding="utf-8") as stream:
        json.dump(result, stream)


def measure(args):
    with gzip.open(args.reference, "rt", encoding="utf-8") as stream:
        reference = json.load(stream)
    counts = Counter()
    latencies = []
    before = peak_rss()
    started = perf_counter()
    with GraphCodes(args.graph, exact_membership=not args.packed, packed_exact=args.packed) as graph:
        open_seconds = perf_counter() - started
        after_open = peak_rss()
        if reference["source"] != graph.manifest["files"]["triples.tsv.gz"]["sha256"]:
            raise ValueError("reference queries belong to a different graph")
        for subject, predicate, expected in reference["queries"]:
            started_ns = perf_counter_ns()
            read = graph.answer(subject, predicate)
            latencies.append((perf_counter_ns() - started_ns) / 1000)
            counts["known" if expected is not None else "unknown"] += 1
            if read != (tuple(expected) if expected is not None else None):
                raise ValueError(f"unexpected graph answer at Q{subject}, P{predicate}")
        report = {
            "neural_parameters": 0, "gpu_bytes": 0, "triples": graph.manifest["triples"],
            "deployment_bytes": sum((args.graph / name).stat().st_size for name in graph.deployment_files),
            "manifest_sha256": file_sha256(args.graph / "manifest.json"),
        }
    latencies.sort()
    report.update(membership="packed-exact" if args.packed else "plain-exact",
                  rss_before_open_bytes=before, rss_after_open_bytes=after_open, rss_peak_bytes=peak_rss(),
                  open_and_verify_seconds=open_seconds, queries=len(latencies), reference_classes=counts,
                  lookup_microseconds={"p50": latencies[len(latencies) // 2],
                                       "p95": latencies[int(.95 * (len(latencies) - 1))]},
                  logical_reference_sha256=file_sha256(args.reference),
                  source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  phase="finished")
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--packed", action="store_true")
    parser.add_argument("--queries", type=int, default=4096)
    args = parser.parse_args()
    if args.queries < 1 or args.reference is None and args.packed:
        parser.error("query count must be positive and packed graph measurements require a reference")
    if args.reference is None:
        sample(args)
    else:
        measure(args)


if __name__ == "__main__":
    main()
