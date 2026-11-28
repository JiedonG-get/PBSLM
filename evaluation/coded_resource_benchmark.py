"""Measure complete reader files, knowledge maps, CPU residency and GPU allocation."""

import argparse
import json
import os
from pathlib import Path
import random
import resource
from time import perf_counter

import torch

from evaluation.coded_queries import make_query
from evaluation.eval_coded_memory import stable_world
from evaluation.provenance import capture
from models.address_reader import load_reader
from models.duplex_lm import file_sha256
from models.program_memory import ProgramMemory
from training.train_duplex_text import write_json


def resident_bytes():
    pages = int(Path("/proc/self/statm").read_text().split()[1])
    return pages * os.sysconf("SC_PAGE_SIZE")


def mapped_resident_bytes(path):
    rss = 0
    current = False
    for line in Path("/proc/self/smaps").read_text().splitlines():
        if line and line[0] in "0123456789abcdef" and "-" in line.split()[0]:
            current = line.endswith(str(path.resolve()))
        elif current and line.startswith("Rss:"):
            rss += int(line.split()[1]) * 1024
    return rss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--knowledge", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--queries", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=56189)
    parser.add_argument("--threshold", type=float, default=0.)
    args = parser.parse_args()
    if args.queries < 1 or args.output.exists() or not 0 <= args.threshold <= 2:
        parser.error("positive query count, valid threshold and new output are required")
    torch.set_num_threads(2)
    imported_rss = resident_bytes()
    if args.device == "cuda":
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats()
    reader, _ = load_reader(args.checkpoint, args.device)
    after_reader = resident_bytes()
    rng = random.Random(912731)
    timings = []
    correct = accepted = 0
    with ProgramMemory(args.knowledge) as memory:
        _, regions, _ = stable_world(args.seed, memory.sites)
        queries = [make_query(rng, "validation", site=site, region=int(regions[site]), attribute=index % 2)
                   for index, site in enumerate(rng.randrange(memory.sites) for _ in range(args.queries))]
        del regions
        for query in queries[:16]:
            reader.read([query.text])
        if args.device == "cuda":
            torch.cuda.synchronize()
        before_inference = resident_bytes()
        for query in queries:
            began = perf_counter()
            address = reader.read([query.text])[0]
            value = memory.answer(*address.key) if address is not None and address.confidence >= args.threshold else None
            if args.device == "cuda":
                torch.cuda.synchronize()
            timings.append(perf_counter() - began)
            target = memory.answer(*query.address)
            accepted += value is not None
            correct += value is not None and value == target
        sorted_times = sorted(timings)
        report = {"device": args.device, "queries": args.queries, "accepted": accepted,
                  "correct": correct, "errors": accepted - correct,
                  "reader_file_bytes": args.checkpoint.stat().st_size,
                  "reader_tensor_bytes": sum(t.numel() * t.element_size() for t in reader.state_dict().values()),
                  "knowledge_file_bytes": args.knowledge.stat().st_size, "sites": memory.sites,
                  "total_deployment_file_bytes": args.checkpoint.stat().st_size + args.knowledge.stat().st_size,
                  "knowledge_index_and_page_bytes": memory.allocated_bytes,
                  "knowledge_mapped_rss_bytes": mapped_resident_bytes(args.knowledge),
                  "rss_imported": imported_rss, "rss_after_reader": after_reader,
                  "rss_before_inference": before_inference, "rss_after_inference": resident_bytes(),
                  "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                  "median_seconds_per_query": sorted_times[len(sorted_times) // 2],
                  "p95_seconds_per_query": sorted_times[int(len(sorted_times) * .95)],
                  "cuda_tensor_allocated_bytes": torch.cuda.memory_allocated() if args.device == "cuda" else 0,
                  "cuda_tensor_peak_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else 0,
                  "checkpoint_sha256": file_sha256(args.checkpoint), "knowledge_sha256": file_sha256(args.knowledge),
                  "provenance": capture(("evaluation/coded_resource_benchmark.py", "models/address_reader.py",
                                          "models/program_memory.py")),
                  "resource_scope": "isolated process; GPU allocation covers this process; other training processes are active"}
    write_json(args.output, report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
