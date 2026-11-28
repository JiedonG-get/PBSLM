"""Compile a verified Wikidata5M prefix and preserve multi-valued graph relations."""

import argparse
import gzip
from io import TextIOWrapper
from pathlib import Path
import re
import resource
import tarfile
from time import perf_counter

import numpy as np

from evaluation.provenance import capture
from models.duplex_lm import file_sha256
from models.graph_codes import FORMAT, GraphCodes
from models.xor_memory import write_xor_memory
from training.train_duplex_text import write_json


TRIPLE = re.compile(rb"Q([0-9]+)\tP([0-9]+)\tQ([0-9]+)\s*")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--triples", type=int, default=1000000)
    parser.add_argument("--fingerprint-bits", type=int, default=12)
    parser.add_argument("--seed", type=int, default=59191)
    parser.add_argument("--predicates", type=int, nargs="+", help="retain only specified integer Wikidata predicates")
    parser.add_argument("--exact-only", action="store_true", help="omit the approximate-membership control")
    args = parser.parse_args()
    if not 1 <= args.triples < (1 << 31) or not 1 <= args.fingerprint_bits <= 28:
        parser.error("positive triple count and valid fingerprint width are required")
    args.output.mkdir(parents=True, exist_ok=False)
    triples = np.empty((args.triples, 3), dtype=np.uint32)
    count = scanned = 0
    selected_predicates = frozenset(args.predicates or ())
    if any(not 0 < predicate < 1 << 20 for predicate in selected_predicates):
        parser.error("predicates must be positive 20-bit IDs")
    source_member = None
    began = perf_counter()
    with tarfile.open(args.source, "r:gz") as archive:
        train = [member for member in archive.getmembers() if member.name.endswith("transductive_train.txt")]
        if len(train) != 1:
            raise ValueError("expected one official transductive training split")
        source_member = train[0].name
        with archive.extractfile(train[0]) as stream:
            for line in stream:
                scanned += 1
                match = TRIPLE.fullmatch(line)
                if match is None:
                    raise ValueError("invalid Wikidata triple row")
                head, relation, tail = map(int, match.groups())
                if not 0 < head < 1 << 32 or not 0 < tail < 1 << 32 or not 0 < relation < 1 << 20:
                    raise ValueError("graph IDs exceed the declared bit widths")
                if selected_predicates and relation not in selected_predicates:
                    continue
                triples[count] = head, relation, tail
                count += 1
                if count == args.triples:
                    break
    if not count:
        raise ValueError("no triples matched the declared source selection")
    triples = triples[:count]
    ordering = np.lexsort((triples[:, 2], triples[:, 1], triples[:, 0]))
    triples = triples[ordering]
    unique = np.ones(len(triples), dtype=bool)
    unique[1:] = np.any(triples[1:] != triples[:-1], axis=1)
    triples = triples[unique]
    packed = (triples[:, 0].astype(np.uint64) << 20) | triples[:, 1].astype(np.uint64)
    starts = np.r_[True, packed[1:] != packed[:-1]].nonzero()[0]
    keys = packed[starts]
    offsets = np.r_[starts, len(triples)].astype("<u4")
    tails = triples[:, 2].astype("<u4")
    keys.astype("<u8").tofile(args.output / "keys.u64")
    offsets.tofile(args.output / "offsets.u32")
    tails.tofile(args.output / "tails.u32")
    with (args.output / "triples.tsv.gz").open("xb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as compressed:
            with TextIOWrapper(compressed, encoding="utf-8") as stream:
                for head, relation, tail in triples:
                    stream.write(f"Q{head}\tP{relation}\tQ{tail}\n")
    bits = max(1, (len(keys) - 1).bit_length())
    fingerprint = min(args.fingerprint_bits, 32 - bits)
    coded = None if args.exact_only else write_xor_memory(
        args.output / "index.xor", keys, np.arange(len(keys), dtype=np.uint32),
        value_bits=bits, fingerprint_bits=fingerprint, seed=args.seed)
    files = {path.name: {"bytes": path.stat().st_size, "sha256": file_sha256(path)} for path in args.output.iterdir()}
    manifest = {"format": FORMAT, "triples": len(triples), "source_rows": count, "addresses": len(keys),
                "source_rows_scanned": scanned, "predicates": sorted(selected_predicates),
                "source_sha256": file_sha256(args.source), "source_member": source_member,
                "source_url": "https://huggingface.co/datasets/intfloat/wikidata5m/resolve/main/wikidata5m_transductive.tar.gz",
                "official_project": "https://deepgraphlearning.github.io/project/wikidata5m",
                "license": "Wikidata structured data CC0", "construction": coded, "files": files}
    write_json(args.output / "manifest.json", manifest)
    if args.exact_only:
        with GraphCodes(args.output, exact_membership=True):
            pass
        return
    rng = np.random.default_rng(args.seed)
    chosen = rng.integers(0, len(keys), min(len(keys), 100000))
    errors = 0
    unknown = 0
    false_unknown = 0
    maximum_subject = int(triples[:, 0].max())
    with GraphCodes(args.output) as coded_bank, GraphCodes(args.output, exact_membership=True) as exact:
        for row in chosen:
            key = int(keys[row])
            errors += coded_bank.answer(key >> 20, key & ((1 << 20) - 1)) != exact.answer(key >> 20, key & ((1 << 20) - 1))
        for _ in range(100000):
            key = int(keys[int(rng.integers(0, len(keys)))])
            subject = int(rng.integers(1, maximum_subject + 1))
            relation = key & ((1 << 20) - 1)
            if exact.answer(subject, relation) is None:
                unknown += 1
                false_unknown += coded_bank.answer(subject, relation) is not None
    exact_bytes = sum(files[name]["bytes"] for name in ("keys.u64", "offsets.u32", "tails.u32"))
    algebraic_bytes = sum(files[name]["bytes"] for name in ("index.xor", "offsets.u32", "tails.u32"))
    report = {"phase": "finished", "manifest": manifest, "compile_seconds": perf_counter() - began,
              "known_queries": len(chosen), "known_errors": errors, "unknown_queries": unknown,
              "unknown_false_answers": false_unknown, "exact_deployment_bytes": exact_bytes,
              "algebraic_deployment_bytes": algebraic_bytes,
              "all_source_and_code_files_bytes": sum(item["bytes"] for item in files.values()),
              "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
              "provenance": capture(("evaluation/compile_graph_codes.py", "models/graph_codes.py", "models/xor_memory.py"))}
    write_json(args.output / "report.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
