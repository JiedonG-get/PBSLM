"""Measure exact bitmap storage, intersection and reversible updates."""

import argparse
from contextlib import closing
from hashlib import sha256
from math import lgamma, log
from pathlib import Path
import random
import statistics
from tempfile import TemporaryDirectory
from time import perf_counter

from evaluation.provenance import capture
from runtime.bit_evidence import PAGE_BITS, BitEvidence
from runtime.bit_evidence_journal import BitEvidenceJournal
from training.train_duplex_text import write_json


def selected(count, universe, rng, clustered):
    if clustered:
        starts = rng.sample(range(universe // PAGE_BITS), (count + PAGE_BITS - 1) // PAGE_BITS)
        rows = (i for page in starts for i in range(page * PAGE_BITS, (page + 1) * PAGE_BITS))
        return set(sorted_index for _, sorted_index in zip(range(count), rows))
    return set(rng.sample(range(universe), count))


def measure(universe, count, clustered, seed):
    rng = random.Random(seed)
    keys = selected(count, universe, rng, clustered)
    other = selected(count, universe, rng, clustered)
    began = perf_counter()
    left = BitEvidence.from_indexes(universe, keys)
    right = BitEvidence.from_indexes(universe, other)
    record = left.dumps()
    compiled = perf_counter() - began
    assert set(BitEvidence.loads(record).positions()) == keys
    began = perf_counter()
    overlap = left & right
    seconds = perf_counter() - began
    assert set(overlap.positions()) == keys & other
    entropy = (lgamma(universe + 1) - lgamma(count + 1) - lgamma(universe - count + 1)) / log(2)
    return left, {"universe": universe, "selected": count, "clustered": clustered, "seed": seed,
                  "bytes": len(record), "bitmap_bytes": universe // 8, "sorted_uint32_bytes": 4 * count,
                  "uniform_fixed_cardinality_bits": entropy, "encoded_sha256": sha256(record).hexdigest(),
                  "build_and_write_seconds": compiled, "intersection_microseconds": seconds * 1e6,
                  "intersection_addresses": overlap.count(), "positions_verified": count}


def journal_check(base, output, seed):
    rng = random.Random(seed)
    positions = [rng.sample(range(base.size), 18) for _ in range(32)]
    shared = positions[0][:3]
    changes = [BitEvidence.from_indexes(base.size, row + shared) for row in positions]
    state = base
    latencies = []
    path = output / "delta.sqlite3"
    with closing(BitEvidenceJournal(path, base)) as journal:
        for index, delta in enumerate(changes):
            begin = perf_counter()
            assert journal.apply(str(index), delta)
            latencies.append((perf_counter() - begin) * 1e6)
            assert not journal.apply(str(index), delta)
            state ^= delta
        assert journal.read() == state
    with closing(BitEvidenceJournal(path, base)) as journal:
        assert journal.read() == state
        order = list(range(len(changes)))
        rng.shuffle(order)
        for index in order:
            assert journal.revoke(str(index)) and not journal.revoke(str(index))
            state ^= changes[index]
            assert journal.read() == state
        assert state == base
    return {"events": len(changes), "overlapping_addresses": len(shared), "arbitrary_revoke_exact": True,
            "duplicate_transactions_idempotent": True, "persistent_reopen_exact": True,
            "journal_bytes": path.stat().st_size, "apply_median_microseconds": statistics.median(latencies)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    universe, seed = 1 << 20, 82451
    results = []
    for count in (256, 4096, 65536, 262144, 524288):
        for clustered in (False, True):
            base, record = measure(universe, count, clustered, seed)
            results.append(record)
    with TemporaryDirectory() as work:
        journal = journal_check(base, Path(work), seed)
    write_json(args.output, {"phase": "finished", "cases": results, "online": journal,
                             "gpu_bytes": 0, "provenance": capture(("evaluation/bit_evidence_capacity.py",
                                                                     "runtime/bit_evidence.py", "runtime/bit_evidence_journal.py"))})


if __name__ == "__main__":
    main()
