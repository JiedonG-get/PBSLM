"""Measure feedback ledger updates with deterministic adapter work held constant."""

import argparse
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import platform
import shutil
import sqlite3
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter_ns
from types import ModuleType

from runtime import online_learning as indexed


ROOT = Path(__file__).resolve().parents[1]
LEGACY_COMMIT = "7dfaf6d39dfa398068e44cac3aff76f0ef84868c"
LEDGER = "runtime/online_learning.py"
OPERATIONS = ("apply", "revoke_inactive", "revoke_active")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def load_legacy():
    source = git("show", f"{LEGACY_COMMIT}:{LEDGER}")
    module = ModuleType("_ledger_history_benchmark_legacy")
    sys.modules[module.__name__] = module
    exec(compile(source, f"{LEGACY_COMMIT}:{LEDGER}", "exec"), module.__dict__)
    return module, hashlib.sha256(source).hexdigest()


class FixedWorkAdapter:
    fingerprint = "deterministic-ledger-history-benchmark-v1"

    def __init__(self):
        self.active = []

    def checkpoint(self):
        return json.dumps(self.active, separators=(",", ":")).encode()

    def restore(self, payload):
        self.active = json.loads(payload)

    def fit(self, records):
        self.active = [[record.event_id, record.slot, record.answer] for record in records]
        return {"steps": 0}


def prepare(path, history):
    with closing(indexed.OnlineLearningSession(FixedWorkAdapter(), ":memory:")) as ledger:
        for number in range(history):
            slot = f"slot-{number % 4}"
            ledger.apply(indexed.Feedback(f"history-{number}", slot, f"Question {slot}",
                                          f"value {number}", "synthetic"))
        with closing(sqlite3.connect(path)) as database:
            ledger._db.backup(database)
            with database:
                database.execute("DROP INDEX updates_feedback_slot")
                database.execute("DROP INDEX updates_revoked_target")


def measure(module, database, rounds):
    samples = {name: [] for name in OPERATIONS}
    receipts = []
    adapter = FixedWorkAdapter()
    with closing(module.OnlineLearningSession(adapter, database)) as ledger:
        for number in range(rounds):
            slot = f"slot-{number % 4}"
            ids = [f"sample-{number}-{index}" for index in range(5)]
            for index in range(3):
                item = module.Feedback(ids[index], slot, f"Question {slot}", f"test value {index}", "synthetic")
                started = perf_counter_ns()
                receipt = ledger.apply(item)
                samples["apply"].append(perf_counter_ns() - started)
                receipts.append(receipt)
            for kind, event_id, target in (
                ("revoke_inactive", ids[3], ids[1]), ("revoke_active", ids[4], ids[2]),
            ):
                started = perf_counter_ns()
                receipt = ledger.revoke(event_id, target_id=target, source="synthetic")
                samples[kind].append(perf_counter_ns() - started)
                receipts.append(receipt)
        return samples, receipts, adapter.checkpoint()


def summarize(samples):
    ordered = sorted(samples)
    return {
        "samples": len(ordered),
        "median_ms": median(ordered) / 1_000_000,
        "p95_ms": ordered[math.ceil(0.95 * len(ordered)) - 1] / 1_000_000,
    }


def compare(histories, repetitions, rounds):
    legacy, legacy_hash = load_legacy()
    modules = {"legacy": legacy, "indexed": indexed}
    results = []
    with tempfile.TemporaryDirectory(prefix="pbslm-ledger-") as folder:
        for history in histories:
            root = Path(folder)
            snapshot = root / f"history-{history}.sqlite3"
            prepare(snapshot, history)
            samples = {arm: {kind: [] for kind in OPERATIONS} for arm in modules}
            for repetition in range(repetitions):
                matches = {}
                arms = tuple(modules)
                if repetition % 2:
                    arms = arms[::-1]
                for arm in arms:
                    database = root / f"history-{history}-{arm}-{repetition}.sqlite3"
                    shutil.copyfile(snapshot, database)
                    latencies, receipts, weights = measure(modules[arm], database, rounds)
                    matches[arm] = (receipts, weights)
                    for kind, timings in latencies.items():
                        samples[arm][kind].extend(timings)
                if matches["legacy"] != matches["indexed"]:
                    raise ValueError(f"ledger results diverged at history {history}, repetition {repetition}")
            results.append({
                "history_updates": history,
                "matched_receipts": repetitions * rounds * 5,
                "latency": {
                    arm: {kind: summarize(values) for kind, values in timing.items()}
                    for arm, timing in samples.items()
                },
            })
    return results, legacy_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--history-updates", nargs="+", type=int, default=[0, 1000, 10000])
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=8)
    args = parser.parse_args()
    if min(args.history_updates) < 0 or min(args.repetitions, args.rounds) < 1:
        parser.error("history sizes must be nonnegative; repetitions and rounds must be positive")
    if len(set(args.history_updates)) != len(args.history_updates) or args.output.exists():
        parser.error("provide distinct history sizes and a new output path")
    revision = git("rev-parse", "HEAD").decode().strip()
    if git("status", "--porcelain"):
        parser.error("benchmark from a clean worktree")
    results, legacy_hash = compare(args.history_updates, args.repetitions, args.rounds)
    report = {
        "scope": "CPU and SQLite ledger costs with a deterministic stub; excludes inference and training.",
        "format": "pbslm.ledger_history_benchmark.v1",
        "legacy_commit": LEGACY_COMMIT, "legacy_ledger_sha256": legacy_hash,
        "indexed_commit": revision, "indexed_ledger_sha256": hashlib.sha256((ROOT / LEDGER).read_bytes()).hexdigest(),
        "repetitions": args.repetitions, "rounds": args.rounds,
        "python": platform.python_version(), "sqlite": sqlite3.sqlite_version,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
