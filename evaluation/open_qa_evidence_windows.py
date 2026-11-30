"""Compare full passages with source-exact, query-centered evidence windows."""

import argparse
from collections import Counter
from math import fsum, log
import json
from pathlib import Path
import re
from time import perf_counter

import torch

from evaluation.open_qa_cache import RetrievalCache
from evaluation.open_qa_data import questions
from evaluation.provenance import capture
from models.duplex_lm import file_sha256
from runtime.open_qa import (ExtractiveReader, LexicalKnowledge, NativeExtractiveReader,
                             benchmark_normalizer, exact_match, query_terms)
from training.train_duplex_text import write_json


WORD = re.compile(r"[^\W_]+")


def evidence_windows(question, passages, size):
    terms = set(query_terms(question))
    if not terms:
        return passages
    frequency = Counter()
    tokenized = []
    for passage in passages:
        words = tuple(WORD.finditer(passage["text"]))
        tokenized.append(words)
        frequency.update(terms.intersection(match.group().lower() for match in words))
    weights = {word: 1 + log((len(passages) + 1) / (frequency[word] + 1)) for word in terms}
    result = []
    for passage, matches in zip(passages, tokenized, strict=True):
        if len(matches) <= size:
            result.append(passage)
            continue
        groups = tuple(match.group().lower() for match in matches)
        best = (0., 0)
        for start in range(0, len(groups), max(1, size // 4)):
            start = min(start, len(groups) - size)
            words = groups[start:start + size]
            score = fsum(weights[word] for word in set(words) & terms)
            if score > best[0]:
                best = score, start
        start = best[1]
        first, last = matches[start].start(), matches[start + size - 1].end()
        result.append({**passage, "text": passage["text"][first:last], "source_offset": first})
    return result


def observe(question, aliases, passages, original, reader, normalize, count):
    words = [f" {text} " for alias in aliases if (text := normalize(alias))]
    before = perf_counter()
    prediction = reader.answer(question, passages)
    seconds = perf_counter() - before
    by_id = {passage["id"]: passage for passage in passages}
    for match in prediction["evidence"]:
        evidence = by_id[match["passage_id"]]
        first, last = match["offset"]
        origin = evidence.get("source_offset", 0)
        if original[match["passage_id"]][first + origin:last + origin] != match["answer"]:
            raise ValueError("the cropped reader returned an invalid source span")
    count.update(questions=1, reader_seconds=seconds, passage_bytes=sum(len(p["text"].encode()) for p in passages),
                 retrieved_alias=any(any(alias in f" {text} " for alias in words)
                                     for text in (normalize(p["text"]) for p in passages)),
                 correct=exact_match(prediction["answer"], aliases, normalize=normalize),
                 correct_span_retained=any(exact_match(match["answer"], aliases, normalize=normalize)
                                           for match in prediction["evidence"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("nq_open", "trivia_qa"), required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--knowledge", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--public-reader", type=Path, required=True)
    parser.add_argument("--native-reader", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    items = [row for row in questions(args.questions, args.dataset) if row["split"] == "test"]
    digest = file_sha256(args.knowledge)
    signature = {"knowledge_sha256": digest, "retrieval_pool": 40, "rerank": False,
                 "focused_retrieval": False, "runtime_sha256": file_sha256(Path(__file__).parents[1] / "runtime/open_qa.py")}
    normalize = benchmark_normalizer(args.dataset)
    readers = {"public": ExtractiveReader(args.public_reader, device="cuda"),
               "native": NativeExtractiveReader(args.native_reader, args.tokenizer, device="cuda")}
    measurements = {reader: {condition: Counter() for condition in ("full", "96_words", "48_words")}
                    for reader in readers}
    knowledge = LexicalKnowledge(args.knowledge)
    cache = RetrievalCache(args.cache, signature)
    started = perf_counter()
    try:
        for first in range(0, len(items), 32):
            group = items[first:first + 32]
            for row in group:
                pool = cache.lookup(knowledge, row["question"])
                if pool is None:
                    raise ValueError("evidence compression requires the matched frozen passage pool")
                passages = pool[:10]
                original = {passage["id"]: passage["text"] for passage in passages}
                variants = {"full": passages, "96_words": evidence_windows(row["question"], passages, 96),
                            "48_words": evidence_windows(row["question"], passages, 48)}
                for name, reader in readers.items():
                    for condition, selected in variants.items():
                        observe(row["question"], row["aliases"], selected, original, reader, normalize,
                                measurements[name][condition])
            print({"dataset": args.dataset, "completed": first + len(group), "questions": len(items)}, flush=True)
    finally:
        cache.close()
        knowledge.close()
    write_json(args.output, {
        "phase": "finished", "stage": "development", "dataset": args.dataset,
        "question_sha256": file_sha256(args.questions), "knowledge_sha256": digest,
        "readers": {name: reader.parameters for name, reader in readers.items()}, "results": measurements,
        "public_reader_sha256": file_sha256(args.public_reader / "model.safetensors"),
        "native_reader_sha256": file_sha256(args.native_reader),
        "seconds": perf_counter() - started,
        "joint_peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "selection": "first ten BM25 passages; weighted coverage of question terms locates one verbatim window per passage",
        "provenance": capture(("evaluation/open_qa_evidence_windows.py", "runtime/open_qa.py")),
    })


if __name__ == "__main__":
    main()
