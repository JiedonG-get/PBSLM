"""Continuously replay generated revisions and independent control queries."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path
import random
from shutil import disk_usage
from tempfile import TemporaryDirectory
from time import monotonic, sleep

import torch

from evaluation.knowledge_lm_live_fields import run
from evaluation.verify_mutable_graph import atomic_json, check, quantiles
from models.file_hash import file_sha256
from runtime.knowledge_lm_cli import load_language_model
from runtime.mutable_graph import MutableGraph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error("provide a positive runtime")
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    cases = json.loads(args.cases.read_bytes())
    model, vocabulary = load_language_model(args.checkpoint, args.device)
    check(vocabulary is None, "a byte-level field action checkpoint is required")
    inputs = {str(path.name): file_sha256(path) for path in (args.cases, args.checkpoint)}
    sources = {}
    checkout = Path(__file__).resolve().parent.parent
    for name in ("evaluation/knowledge_lm_endurance.py", "evaluation/knowledge_lm_live_fields.py",
                 "runtime/knowledge_lm.py", "models/knowledge_lm.py"):
        with (checkout / name).open("rb") as source:
            sources[name] = file_digest(source, "sha256").hexdigest()
    rng = random.Random(960145)
    counts = Counter()
    latencies = []
    started = monotonic()
    publish_at = started
    while True:
        check(disk_usage(args.output).free >= 4 << 30, "disk space fell below the replay reserve")
        case = rng.choice(cases)
        change = not case["absent"] and len(case["target"].encode()) > 1
        with TemporaryDirectory(dir=args.output) as work:
            with MutableGraph(Path(work) / "graph.sqlite") as graph:
                trace = run(graph, model, case, change=change)
        check(trace["exact"], "the generated sentence differs from the frozen result")
        if not case["absent"]:
            check(trace["exact_evidence"], "the generated sentence cited another fact")
        if change:
            check(trace["revised"]["text"] == trace["expected_revised"], "the generator missed a current revision")
        counts.update(cases=1, exact=1, verified_paths=int(not case["absent"]),
                      correct_refusals=int(case["absent"]), interrupted_and_restored=int(change))
        latencies.append(trace["latency_ns"])
        now = monotonic()
        complete = now - started >= args.seconds
        if complete or now >= publish_at:
            atomic_json(args.output / "progress.json", {"phase": "complete" if complete else "running",
                        "elapsed_seconds": now - started, "required_seconds": args.seconds,
                        "counts": dict(counts), "available_disk_bytes": disk_usage(args.output).free,
                        "updated_utc": datetime.now(timezone.utc).isoformat(), "latency": quantiles(latencies),
                        "input_sha256": inputs, "source_sha256": sources, "device": args.device})
            publish_at = now + 30
            latencies.clear()
        if complete:
            break
        sleep(min(.8, max(0, args.seconds - (now - started))))


if __name__ == "__main__":
    main()
