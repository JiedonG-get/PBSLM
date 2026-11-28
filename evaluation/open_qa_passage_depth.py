"""Measure passage coverage and answer extraction under matched retrieval depths."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import torch

from evaluation.open_qa_cache import RetrievalCache, RetrievalWorkers
from evaluation.open_qa_data import questions
from evaluation.provenance import capture
from models.duplex_lm import file_sha256
from runtime.open_qa import ExtractiveReader, LexicalKnowledge, benchmark_normalizer, exact_match, normalized
from training.train_duplex_text import write_json


def diversify(passages, limit=10):
    counts = Counter()
    selected = []
    deferred = []
    for passage in passages:
        article = normalized(passage["title"])
        if counts[article] >= 2:
            deferred.append(passage)
        else:
            counts[article] += 1
            selected.append(passage)
    return (selected + deferred)[:limit]


def study(args):
    torch.set_num_threads(2)
    items = [item for item in questions(args.questions, args.dataset) if item["split"] == "test"]
    corpus_sha = file_sha256(args.knowledge)
    question_sha = file_sha256(args.questions)
    policy = {"knowledge_sha256": corpus_sha, "retrieval_pool": 40, "rerank": False,
              "focused_retrieval": False, "runtime_sha256": file_sha256(Path(__file__).parents[1] / "runtime/open_qa.py")}
    reader = ExtractiveReader(args.reader, device=args.device)
    reader_sha = file_sha256(args.reader / "model.safetensors")
    normalize = benchmark_normalizer(args.dataset)
    results = {name: Counter() for name in ("top10", "diversified10", "top40")}
    knowledge = LexicalKnowledge(args.knowledge)
    workers = RetrievalWorkers(knowledge, 4)
    cache = RetrievalCache(args.cache, policy)
    began = perf_counter()
    try:
        for first in range(0, len(items), 32):
            subset = items[first:first + 32]
            for item, (candidates, _, _) in zip(subset, workers.batch(subset, cache, 40), strict=True):
                aliases = [f" {text} " for alias in item["aliases"] if (text := normalize(alias))]
                selected = {"top10": candidates[:10], "diversified10": diversify(candidates), "top40": candidates}
                for label, passages in selected.items():
                    before = perf_counter()
                    prediction = reader.answer(item["question"], passages)
                    elapsed = perf_counter() - before
                    contains = any(any(alias in f" {text} " for alias in aliases)
                                   for text in (normalize(passage["text"]) for passage in passages))
                    correct = exact_match(prediction["answer"], item["aliases"], normalize=normalize)
                    retained = any(exact_match(entry["answer"], item["aliases"], normalize=normalize)
                                   for entry in prediction["evidence"])
                    results[label].update(questions=1, retrieved_alias=contains, correct=correct,
                                          correct_span_retained=retained, reader_seconds=elapsed)
            cache.commit()
            print({"dataset": args.dataset, "processed": first + len(subset), "questions": len(items)}, flush=True)
    finally:
        workers.close()
        cache.close()
        knowledge.close()
    write_json(args.output, {
        "dataset": args.dataset, "stage": "development", "phase": "finished",
        "question_sha256": question_sha, "knowledge_sha256": corpus_sha,
        "knowledge_bytes": args.knowledge.stat().st_size, "reader_sha256": reader_sha,
        "neural_parameters": reader.parameters, "results": {key: dict(value) for key, value in results.items()},
        "seconds": perf_counter() - began,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else 0,
        "selection": "same questions and ranked BM25 candidate pool; diversity retains at most two passages per title when possible",
        "provenance": capture(("evaluation/open_qa_passage_depth.py", "runtime/open_qa.py", "evaluation/open_qa_cache.py")),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, required=True, help="previously reserved development questions")
    parser.add_argument("--dataset", choices=("nq_open", "trivia_qa"), required=True)
    parser.add_argument("--knowledge", type=Path, required=True)
    parser.add_argument("--reader", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    study(parser.parse_args())


if __name__ == "__main__":
    main()
