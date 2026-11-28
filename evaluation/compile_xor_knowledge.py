"""Compile confirmed program-page facts into the same runtime's algebraic bank."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from evaluation.provenance import capture
from models.duplex_lm import file_sha256
from models.knowledge_bank import open_knowledge
from models.program_memory import ProgramMemory
from models.xor_memory import write_xor_memory
from training.train_duplex_text import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fingerprint-bits", type=int, default=24)
    parser.add_argument("--seed", type=int, default=67183)
    args = parser.parse_args()
    if not 1 <= args.fingerprint_bits <= 28:
        parser.error("fingerprints must use one to 28 bits")
    args.output.mkdir(parents=True, exist_ok=False)
    keys, labels = [], []
    with ProgramMemory(args.source) as memory:
        sites = memory.sites
        for page in range(memory.pages):
            values, regions, valid = memory.page(page)
            rows, attributes = np.nonzero(valid)
            identities = rows.astype(np.uint64) + page * memory.page_size
            packed = (identities << 5) | (regions[rows].astype(np.uint64) << 1) | attributes.astype(np.uint64)
            keys.append(packed)
            labels.append(values[rows, attributes])
    keys, labels = np.concatenate(keys), np.concatenate(labels)
    target = args.output / "knowledge.xor"
    started = perf_counter()
    compiled = write_xor_memory(target, keys, labels, fingerprint_bits=args.fingerprint_bits, seed=args.seed)
    elapsed = perf_counter() - started
    with open_knowledge(target) as algebraic, ProgramMemory(args.source) as source:
        rng = np.random.default_rng(args.seed + 1)
        chosen = rng.integers(0, len(keys), min(100000, len(keys)))
        errors = 0
        for index in chosen:
            key = int(keys[index])
            actual = algebraic.answer(key >> 5, (key >> 1) & 15, key & 1)
            errors += actual != int(labels[index])
        misses = 0
        negatives = 0
        for _ in range(100000):
            site = int(rng.integers(0, sites * 2))
            region = int(rng.integers(0, 16))
            attribute = int(rng.integers(0, 2))
            expected = source.answer(site, region, attribute)
            if expected is None:
                negatives += 1
                misses += algebraic.answer(site, region, attribute) is not None
    report = {"phase": "finished", "source_sha256": file_sha256(args.source),
              "knowledge_sha256": file_sha256(target), "source_sites": sites,
              "source_bytes": args.source.stat().st_size, **compiled, "compile_seconds": elapsed,
              "known_queries": len(chosen), "known_errors": errors,
              "unknown_queries": negatives, "unknown_false_answers": misses,
              "provenance": capture(("evaluation/compile_xor_knowledge.py", "models/knowledge_bank.py",
                                      "models/xor_memory.py", "runtime/coded_cli.py"))}
    write_json(args.output / "report.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
