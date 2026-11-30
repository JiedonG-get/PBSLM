"""Measure retained knowledge, local updates and the complete persistent audit cost."""

import argparse
import json
from pathlib import Path
import random
import resource
from time import perf_counter

import numpy as np
import torch

from evaluation.coded_queries import make_query
from evaluation.eval_coded_memory import stable_world
from evaluation.provenance import capture
from models.address_reader import Address, load_reader
from models.duplex_lm import file_sha256
from models.program_memory import ProgramMemory, write_memory
from runtime.coded_memory import CodedMemory, open_session, slot_for
from runtime.online_learning import Feedback
from training.train_duplex_text import write_json


class AddressControl:
    """A fixed-grammar address control, measured separately from learned routing."""

    def eval(self):
        return self

    def read(self, texts):
        return [Address(*(int(value) for value in text.split()), 1.) for text in texts]


def disk_bytes(path):
    return sum(file.stat().st_size for file in path.parent.glob(path.name + "*") if file.is_file())


def benchmark(directory, reader, reader_hash, base, *, indexed, count, learned):
    directory.mkdir(parents=True)
    database = directory / "updates.sqlite3"
    adapter = CodedMemory(reader, base, reader_hash, threshold=0.)
    session = open_session(adapter, database, capacity=count + 1, indexed=indexed)
    rng = random.Random(79391)
    records = []
    timings = []
    queries = []
    initial = [base.answer(site, 3, 0) for site in range(base.sites)]
    try:
        for index in range(count):
            site, region, attribute = base.sites + index, index % 16, index % 2
            if learned:
                question = make_query(rng, "validation", site=site, region=region, attribute=attribute).text
            else:
                question = f"{site} {region} {attribute}"
            record = Feedback(f"learn-{index}", slot_for(site, region, attribute), question, str(rng.randrange(16)), "generated-growth")
            began = perf_counter()
            session.apply(record)
            timings.append(perf_counter() - began)
            records.append(record)
            queries.append(question)
        checkpoints = list(range(0, count, max(1, count // 128)))
        learned_correct = sum(session.generate([], question=queries[index])[0] == records[index].answer for index in checkpoints)
        repeated = session.apply(records[-1])["replayed"]
        target = records[-1]
        changed = Feedback("correct-last", target.slot, target.question, str((int(target.answer) + 1) % 16), "generated-growth")
        session.apply(changed)
        corrected = session.generate([], question=target.question)[0] == changed.answer
        session.revoke("undo-last-correction", target_id=changed.event_id, source="generated-growth")
        restored = session.generate([], question=target.question)[0] == target.answer
        session.revoke("remove-last", target_id=target.event_id, source="generated-growth")
        forgotten = session.generate([], question=target.question)[0] == "不确定"
        rejected = False
        before_version = session.version
        try:
            session.apply(Feedback("bad-slot", "mismatched-address", records[0].question, "15", "generated-growth"))
        except ValueError:
            rejected = True
        failure_atomic = rejected and session.version == before_version
        stable = [base.answer(site, 3, 0) for site in range(base.sites)] == initial
        report = {"indexed": indexed, "learned_address_reader": learned, "new_facts": count,
                  "new_fact_probe_count": len(checkpoints), "new_fact_probe_correct": learned_correct,
                  "update_seconds": sum(timings), "first_32_update_median_seconds": float(np.median(timings[:32])),
                  "last_32_update_median_seconds": float(np.median(timings[-32:])),
                  "base_knowledge_retained": stable, "duplicate_replayed": repeated, "correction_correct": corrected,
                  "revocation_restored_previous": restored, "revocation_removed_new_fact": forgotten,
                  "failed_update_atomic": failure_atomic, "database_and_wal_bytes_live": disk_bytes(database),
                  "snapshot_payload_bytes": None if indexed else len(adapter.checkpoint()),
                  "indexed_statistics": session.statistics() if indexed else None}
    finally:
        session.close()
    adapter = CodedMemory(reader, base, reader_hash, threshold=0.)
    reopened = open_session(adapter, database, capacity=count + 1, indexed=indexed)
    try:
        report["reopened_correct"] = reopened.generate([], question=records[0].question)[0] == records[0].answer
        report["committed_version"] = reopened.version
    finally:
        reopened.close()
    report["database_bytes_after_close"] = disk_bytes(database)
    report["process_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--indexed-sizes", type=int, nargs="+", default=(512, 8192, 65536))
    parser.add_argument("--snapshot-sizes", type=int, nargs="+", default=(32, 128, 512))
    parser.add_argument("--learned-size", type=int, default=2048)
    args = parser.parse_args()
    if min(*args.indexed_sizes, *args.snapshot_sizes, args.learned_size) < 1:
        parser.error("positive update counts are required")
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    values, regions, valid = stable_world(119391, 512)
    path = args.output / "base.cdm"
    write_memory(path, values, regions, valid, page_codec="adaptive")
    reader, _ = load_reader(args.checkpoint)
    rows = []
    with ProgramMemory(path) as base:
        for indexed, sizes in ((False, args.snapshot_sizes), (True, args.indexed_sizes)):
            for count in sizes:
                row = benchmark(args.output / f"{'indexed' if indexed else 'snapshot'}-{count}", AddressControl(),
                                "a" * 64, base, indexed=indexed, count=count, learned=False)
                rows.append(row)
                write_json(args.output / "progress.json", {"phase": "running", "results": rows})
                print(json.dumps(row), flush=True)
        row = benchmark(args.output / f"learned-{args.learned_size}", reader, file_sha256(args.checkpoint), base,
                        indexed=True, count=args.learned_size, learned=True)
        rows.append(row)
    report = {"phase": "finished", "checkpoint_sha256": file_sha256(args.checkpoint), "results": rows,
              "provenance": capture(("evaluation/coded_online_growth.py", "runtime/indexed_codes.py",
                                      "runtime/coded_memory.py", "runtime/online_learning.py"))}
    write_json(args.output / "report.json", report)


if __name__ == "__main__":
    main()
