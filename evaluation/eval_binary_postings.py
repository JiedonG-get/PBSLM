"""Benchmark binary Wikipedia retrieval against BM25 on the same audited questions."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import json
from pathlib import Path
import resource
import statistics
from time import perf_counter

from evaluation.abstract_reader_direct import partitions
from evaluation.cache_abstract_reader_evidence import PASSAGES, signature
from evaluation.open_qa_cache import RetrievalCache
from evaluation.provenance import capture
from models.file_hash import file_sha256
from runtime.binary_postings import BinaryPostings
from runtime.open_qa import LexicalKnowledge, benchmark_normalizer
from training.train_duplex_text import write_json


def hybrid_passages(primary, alternate, alternate_budget=4):
    prefix = list(primary[:PASSAGES - alternate_budget])
    seen = {passage["id"] for passage in prefix}
    for passage in [*alternate, *primary]:
        if len(prefix) == PASSAGES:
            break
        if passage["id"] not in seen:
            seen.add(passage["id"])
            prefix.append(passage)
    return prefix


def contains(passages, aliases, normalize):
    return any(any(f" {alias} " in f" {text} " for alias in aliases)
               for text in (normalize(passage["text"]) for passage in passages))


def evaluate(questions, knowledge, binary_index, cache, retrieval, dataset):
    normalize = benchmark_normalizer(dataset)
    timings, counts = [], Counter()
    with (closing(LexicalKnowledge(knowledge)) as source,
          closing(BinaryPostings(binary_index, retrieval["knowledge_sha256"])) as posting,
          closing(RetrievalCache(cache, retrieval)) as previous):
        for row in questions:
            aliases = {text for alias in row["aliases"] if (text := normalize(alias))}
            began = perf_counter()
            addresses = posting.query_ids(row["question"], PASSAGES)
            binary = source.passages_by_id(addresses)
            timings.append(perf_counter() - began)
            lexical = previous.lookup(source, row["question"])
            if lexical is None:
                raise ValueError("BM25 cache does not contain the frozen question")
            bit_hit, lexical_hit = contains(binary, aliases, normalize), contains(lexical, aliases, normalize)
            hybrid_hit = contains(hybrid_passages(lexical, binary), aliases, normalize)
            counts.update(questions=1, bit_hits=bit_hit, bm25_hits=lexical_hit, either=bit_hit or lexical_hit,
                          bit_only=bit_hit and not lexical_hit, bm25_only=lexical_hit and not bit_hit,
                          hybrid_hits=hybrid_hit, hybrid_gains=hybrid_hit and not lexical_hit,
                          hybrid_losses=lexical_hit and not hybrid_hit,
                          bit_found_passages=bool(binary), bit_total_passages=len(binary),
                          common_passages=len({p["id"] for p in binary} & {p["id"] for p in lexical}))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    return counts, timings, peak


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("questions", "knowledge", "binary-index", "cache", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--workers", default=6, choices=range(1, 13), type=int, metavar="[1-12]")
    args = parser.parse_args()
    started = perf_counter()
    report, _, questions = partitions(args.questions)
    retrieval = signature(args.knowledge)
    test = questions["test"]
    chunks = [test[index:index + 512] for index in range(0, len(test), 512)]
    total, timings, peaks = Counter(), [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(evaluate, chunk, args.knowledge, args.binary_index, args.cache, retrieval, report["dataset"])
                for chunk in chunks]
        for job in jobs:
            counts, latency, peak = job.result()
            total.update(counts)
            timings.extend(latency)
            peaks.append(peak)
            print(json.dumps(total), flush=True)
    result = {"phase": "finished", "dataset": report["dataset"], "counts": total, "bm25_signature": retrieval,
              "hybrid_passage_budget": {"bm25_prefix": PASSAGES - 4, "total": PASSAGES},
              "binary_sha256": file_sha256(args.binary_index), "binary_index_bytes": args.binary_index.stat().st_size,
              "questions_sha256": file_sha256(args.questions / "frozen-questions.jsonl.gz"),
              "latency_median_ms": statistics.median(timings) * 1000., "disk_knowledge_bytes": args.knowledge.stat().st_size,
              "peak_worker_rss_bytes": max(peaks), "gpu_bytes": 0, "workers": args.workers, "seconds": perf_counter() - started,
              "provenance": capture(("scripts/data/compile_binary_postings.py", "evaluation/eval_binary_postings.py",
                                     "runtime/binary_postings.py", "runtime/bit_evidence.py"))}
    write_json(args.output, result)


if __name__ == "__main__":
    main()
