"""Measure stand-alone CPU deployment of an immutable Wikidata relation bank."""

import argparse
import gzip
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from models.file_hash import file_sha256
from models.graph_codes import GraphCodes
from models.relation_paths import RelationPaths


def peak_rss():
    # Linux ru_maxrss can retain the launcher's high-water mark across exec.
    return next(int(line.split()[1]) * 1024 for line in Path("/proc/self/status").read_text().splitlines()
                if line.startswith("VmHWM:"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--knowledge", type=Path, required=True)
    parser.add_argument("--prediction-reference", type=Path, required=True)
    parser.add_argument("--membership", choices=("exact", "packed-exact"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    relation = (19, 17)
    with gzip.open(args.prediction_reference, "rt", encoding="utf-8") as stream:
        reference = [(int(row["subject"][1:]), frozenset(int(item[1:]) for item in row["target"]))
                     for row in map(json.loads, stream) if row["path"] == ["P19", "P17"]]
    rss_before_open = peak_rss()
    started = perf_counter()
    with GraphCodes(args.knowledge, exact_membership=args.membership == "exact",
                    packed_exact=args.membership == "packed-exact") as graph:
        seconds_to_open = perf_counter() - started
        rss_after_open = peak_rss()
        sizes = {name: path.stat().st_size for name in graph.manifest["files"]
                 if (path := args.knowledge / name).is_file() and name != "triples.tsv.gz"}
        sizes["manifest.json"] = (args.knowledge / "manifest.json").stat().st_size
        used = {"keys.u64", "tails.u32", "offsets.u32", "manifest.json"}
        if graph.packed is not None:
            used.remove("keys.u64")
            used.add("keys.pages")
            if "offsets.sparse" in sizes:
                used.remove("offsets.u32")
                used.add("offsets.sparse")
        latencies = []
        correct = 0
        for subject, expected in reference:
            started = perf_counter()
            seen = RelationPaths.execute(graph, subject, relation)
            latencies.append((perf_counter() - started) * 1e6)
            correct += seen == expected
        rss_peak = peak_rss()
    if correct != len(reference) or not reference or "torch" in sys.modules:
        raise RuntimeError("stand-alone graph read did not exactly reproduce all reference answers")
    latencies.sort()
    sources = Path(__file__).resolve().parents[1]
    paths = ("evaluation/graph_storage_rss.py", "models/graph_codes.py", "models/graph_key_pages.py",
             "models/graph_degree_offsets.py", "models/file_hash.py", "models/relation_paths.py")
    report = {
        "membership": args.membership, "deployment_bytes": {name: sizes[name] for name in sorted(used)},
        "rss_before_open_bytes": rss_before_open, "rss_after_open_bytes": rss_after_open,
        "rss_peak_bytes": rss_peak, "open_and_verify_seconds": seconds_to_open,
        "questions": len(reference), "correct": correct, "neural_parameters": 0, "gpu_bytes": 0,
        "microseconds": {"p50": latencies[len(latencies) // 2], "p95": latencies[int(.95 * (len(latencies) - 1))]},
        "prediction_reference_sha256": file_sha256(args.prediction_reference),
        "manifest_sha256": file_sha256(args.knowledge / "manifest.json"),
        "source_hashes": {name: file_sha256(sources / name) for name in paths},
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=sources, text=True).strip(),
        "scope": "fixed two-hop query with supplied IDs on Linux, no Torch import, process peak RSS includes NumPy",
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
