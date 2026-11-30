"""Compare executable knowledge codes on identical random and structured worlds."""

import argparse
import json
import pickle
from pathlib import Path
import resource
from time import perf_counter
import zlib

import numpy as np

from evaluation.provenance import capture
from models.duplex_lm import file_sha256
from models.program_memory import AffineHypotheses, PAGE_SIZE, ProgramMemory, pack_nibbles, write_memory
from training.train_duplex_text import write_json


SOURCES = ("models/program_memory.py", "evaluation/program_memory_capacity.py")


def world(seed, sites, exceptions):
    rng = np.random.default_rng(seed)
    pages = (sites + PAGE_SIZE - 1) // PAGE_SIZE
    programs = rng.integers(0, 16, (pages, 2, 2), dtype=np.uint16)
    rows = np.arange(sites)
    coefficients = programs[rows // PAGE_SIZE]
    values = ((coefficients[:, :, 0] * (rows[:, None] % PAGE_SIZE) + coefficients[:, :, 1]) % 16).astype(np.uint8)
    mask = rng.random((sites, 2)) < exceptions
    values[mask] = rng.integers(0, 16, int(mask.sum()), dtype=np.uint8)
    regions = rng.integers(0, 16, sites, dtype=np.uint8)
    valid = rng.random((sites, 2)) >= .1
    return values, regions, valid


def verify(memory, values, regions, valid, *, count, seed):
    checked_facts = 0
    for page in range(memory.pages):
        decoded, decoded_regions, decoded_valid = memory.page(page)
        start = page * PAGE_SIZE
        stop = start + len(decoded)
        np.testing.assert_array_equal(decoded, values[start:stop])
        np.testing.assert_array_equal(decoded_regions, regions[start:stop])
        np.testing.assert_array_equal(decoded_valid, valid[start:stop])
        checked_facts += decoded.size
    rng = np.random.default_rng(seed)
    rows = rng.integers(0, len(values), count)
    attrs = rng.integers(0, 2, count)
    errors = 0
    false_unknown = 0
    began = perf_counter()
    for row, attr in zip(rows, attrs, strict=True):
        expected = int(values[row, attr]) if valid[row, attr] else None
        errors += memory.answer(int(row), int(regions[row]), int(attr)) != expected
        false_unknown += memory.answer(int(row), (int(regions[row]) + 1) % 16, int(attr)) is not None
    seconds = perf_counter() - began
    return {"queries": count, "errors": errors, "wrong_region_false_answers": false_unknown,
            "exhaustive_facts_restored": checked_facts,
            "seconds": seconds, "microseconds_per_paired_query": seconds * 1e6 / count,
            "allocated_index_and_page_bytes": memory.allocated_bytes,
            "outside_capacity_abstains": memory.answer(len(values) + 3, 0, 0) is None}


def rules(seed, exceptions, count=1024):
    rng = np.random.default_rng(seed)
    answered = correct = contradictions = 0
    for _ in range(count):
        a, b = map(int, rng.integers(0, 16, 2))
        values = (a * np.arange(32) + b) % 16
        corrupt = rng.random(32) < exceptions
        values[corrupt] = rng.integers(0, 16, int(corrupt.sum()))
        learner = AffineHypotheses()
        for position in (0, 1, 5):
            learner.observe(position, int(values[position]))
        contradictions += not len(learner.parameters)
        for position in range(16, 32):
            value = learner.answer(position)
            answered += value is not None
            correct += value is not None and value == int(values[position])
    return {"systems": count, "questions": count * 16, "answered": answered, "correct": correct,
            "errors": answered - correct, "contradictions": contradictions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=(512, 8192, 65536, 1048576))
    parser.add_argument("--seeds", type=int, nargs="+", default=(1933, 2707))
    parser.add_argument("--queries", type=int, default=10000)
    args = parser.parse_args()
    if min(*args.sizes, args.queries) < 1:
        parser.error("positive sizes and query counts are required")
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    provenance = capture(SOURCES)
    for seed in args.seeds:
        for sites in args.sizes:
            for exception_rate in (0., .02, .2, 1.):
                values, regions, valid = world(seed, sites, exception_rate)
                raw = pack_nibbles(values) + pack_nibbles(regions) + np.packbits(valid.ravel(), bitorder="little").tobytes()
                entry = {"seed": seed, "sites": sites, "facts": sites * 2,
                         "replacement_probability": exception_rate, "raw_packed_bytes": len(raw),
                         "zlib_bytes": len(zlib.compress(raw, level=9)), "variants": {}}
                for name, programs, codec in (("literal", False, "none"), ("program", True, "none"),
                                              ("block_zlib", False, "zlib"), ("adaptive", True, "adaptive")):
                    path = args.output / f"world-{seed}-{sites}-{exception_rate}-{name}.cdm"
                    began = perf_counter()
                    size = write_memory(path, values, regions, valid, programs=programs, page_codec=codec)
                    elapsed = perf_counter() - began
                    with ProgramMemory(path) as memory:
                        measured = verify(memory, values, regions, valid, count=args.queries, seed=seed + 1)
                    entry["variants"][name] = {"file_bytes": size, "compile_seconds": elapsed,
                                                "sha256": file_sha256(path), **measured}
                if sites <= 65536:
                    dictionary = {(int(row), int(regions[row]), int(attr)): int(values[row, attr])
                                  for row, attr in np.argwhere(valid)}
                    entry["pickled_dictionary_bytes"] = len(pickle.dumps(dictionary, protocol=5))
                    del dictionary
                entry["process_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
                results.append(entry)
                write_json(args.output / "progress.json", {"phase": "running", "results": results})
                print(json.dumps(entry), flush=True)
    report = {"phase": "finished", "provenance": provenance, "results": results,
              "rules": [{"replacement_probability": rate, **rules(1933, rate)} for rate in (0., .02, .2)]}
    write_json(args.output / "report.json", report)


if __name__ == "__main__":
    main()
