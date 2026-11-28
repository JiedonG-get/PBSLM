"""Measure arbitrary-address retrieval codes and their unknown-key error cost."""

import argparse
import json
from pathlib import Path
import pickle
import resource
from time import perf_counter

import numpy as np

from evaluation.coded_risk import risk_upper
from evaluation.provenance import capture
from models.duplex_lm import file_sha256
from models.xor_memory import XorMemory, write_xor_memory
from training.train_duplex_text import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=(8192, 65536, 1048576))
    parser.add_argument("--fingerprints", type=int, nargs="+", default=(4, 8, 12, 16))
    parser.add_argument("--seeds", type=int, nargs="+", default=(1933, 2707))
    parser.add_argument("--queries", type=int, default=100000)
    parser.add_argument("--value-bits", type=int, default=4)
    args = parser.parse_args()
    if min(*args.sizes, args.queries) < 1 or not 1 <= args.value_bits <= 31:
        parser.error("positive sizes and one to 31 value bits are required")
    if any(not 1 <= bits <= 31 or bits + args.value_bits > 32 for bits in args.fingerprints):
        parser.error("fingerprints and values must fit 32 bits together")
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    provenance = capture(("evaluation/xor_memory_capacity.py", "models/xor_memory.py", "evaluation/coded_risk.py"))
    for seed in args.seeds:
        for size in args.sizes:
            rng = np.random.default_rng(seed + size)
            candidates = rng.integers(0, 1 << 63, size * 2, dtype=np.uint64)
            _, first = np.unique(candidates, return_index=True)
            keys = candidates[np.sort(first)[:size]]
            values = rng.integers(0, 1 << args.value_bits, size, dtype=np.uint32)
            negatives = rng.integers(0, 1 << 63, args.queries * 2, dtype=np.uint64)
            negatives = negatives[~np.isin(negatives, keys)][:args.queries]
            if len(negatives) != args.queries:
                raise RuntimeError("not enough independent unknown keys")
            selected = rng.integers(0, size, min(args.queries, size))
            dictionary_bytes = None
            if size <= 65536:
                dictionary_bytes = len(pickle.dumps(dict(zip(map(int, keys), map(int, values), strict=True)), protocol=5))
            for bits in args.fingerprints:
                path = args.output / f"xor-{seed}-{size}-{bits}.xor"
                began = perf_counter()
                metadata = write_xor_memory(path, keys, values, fingerprint_bits=bits, value_bits=args.value_bits, seed=seed)
                compile_seconds = perf_counter() - began
                with XorMemory(path) as memory:
                    began = perf_counter()
                    known = [memory.answer(int(keys[index])) for index in selected]
                    known_seconds = perf_counter() - began
                    errors = sum(value != int(values[index]) for value, index in zip(known, selected, strict=True))
                    began = perf_counter()
                    mistaken = [int(key) for key in negatives if memory.answer(int(key)) is not None]
                    unknown_seconds = perf_counter() - began
                result = {"world_seed": seed, **metadata, "compile_seconds": compile_seconds,
                          "known_questions": len(selected), "known_errors": errors,
                          "known_microseconds_per_query": known_seconds * 1e6 / len(selected),
                          "unknown_questions": len(negatives), "unknown_false_answers": len(mistaken),
                          "unknown_false_answer_rate": len(mistaken) / len(negatives),
                          "unknown_risk_upper_95": risk_upper(len(mistaken), len(negatives), .05),
                          "unknown_seconds": unknown_seconds, "nominal_fingerprint_probability": 2. ** -bits,
                          "sha256": file_sha256(path), "dictionary_pickle_bytes": dictionary_bytes,
                          "source_address_and_value_bits": int(size) * (64 + args.value_bits),
                          "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                          "false_answer_key_examples": mistaken[:8]}
                results.append(result)
                write_json(args.output / "progress.json", {"phase": "running", "results": results})
                print(json.dumps(result), flush=True)
    write_json(args.output / "report.json", {"phase": "finished", "results": results,
                                               "provenance": provenance})


if __name__ == "__main__":
    main()
