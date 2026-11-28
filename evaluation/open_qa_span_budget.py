"""Measure candidate recall when each source passage can supply several spans."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
from math import exp, fsum, log2
from pathlib import Path
import sqlite3
from time import perf_counter

import torch

from evaluation.open_qa_candidate_fusion import fuse
from evaluation.open_qa_data import questions
from evaluation.provenance import capture
from models.file_hash import file_sha256
from runtime.open_qa import (ExtractiveReader, LexicalKnowledge, benchmark_normalizer, exact_match, normalized)
from runtime.open_qa_titles import TitleLookup, merge_passages
from training.train_duplex_text import write_json


def fuse_normalized_spans(evidence, ranks, normalize):
    """Give each passage a bounded vote shared across its candidate spans."""
    passages = defaultdict(list)
    for candidate in evidence:
        if normalize(candidate["answer"]):
            passages[candidate["passage_id"]].append(candidate)
    support = defaultdict(dict)
    representatives = {}
    for passage, candidates in passages.items():
        highest = max(item["margin"] for item in candidates)
        weights = [exp((item["margin"] - highest) / 2.) for item in candidates]
        evidence_strength = 1. / (1. + exp(-max(-60., min(60., highest))))
        allocation = evidence_strength / (fsum(weights) * log2(2 + ranks[passage]))
        for candidate, weight in zip(candidates, weights, strict=True):
            key = normalize(candidate["answer"])
            source = normalized(candidate["title"])
            vote = allocation * weight
            support[key][source] = max(vote, support[key].get(source, 0.))
            if key not in representatives or vote > representatives[key][0]:
                representatives[key] = vote, candidate["answer"]
    if not support:
        return None
    best = max(support, key=lambda key: (fsum(support[key].values()), key))
    return representatives[best][1]


def study(args):
    torch.set_num_threads(2)
    corpus_hash = file_sha256(args.knowledge)
    reader = ExtractiveReader(args.reader, device=args.device)
    normalize = benchmark_normalizer(args.dataset)
    rows = [row for row in questions(args.questions, args.dataset) if row["split"] == "test"]
    totals = {budget: Counter() for budget in (1, 3, 5)}
    began = perf_counter()
    with (closing(LexicalKnowledge(args.knowledge)) as corpus,
          closing(TitleLookup(args.titles, corpus_hash)) as titles,
          closing(sqlite3.connect(args.cache.resolve().as_uri() + "?mode=ro", uri=True)) as cache):
        signature = json.loads(cache.execute("SELECT signature FROM metadata").fetchone()[0])
        if signature["knowledge_sha256"] != corpus_hash or signature["retrieval_pool"] != 40:
            raise ValueError("span budgets require the same 40-passage retrieval cache")
        for index, row in enumerate(rows, start=1):
            question = row["question"]
            cached = cache.execute("SELECT passages FROM evidence WHERE question=?", (question,)).fetchone()
            if cached is None:
                raise ValueError(f"missing retrieval for question {row['id']}")
            bm25 = corpus.passages_by_id(json.loads(cached[0]))
            passages = merge_passages(bm25, titles.passages(corpus, question, limit=12), 40)
            ranks = {item["id"]: position for position, item in enumerate(passages, 1)}
            full = reader.answer(question, passages, evidence_limit=5 * len(passages), spans_per_passage=5)
            for budget, summary in totals.items():
                counts = Counter()
                evidence = []
                for candidate in full["evidence"]:
                    passage = candidate["passage_id"]
                    if counts[passage] < budget:
                        evidence.append(candidate)
                        counts[passage] += 1
                answer, _ = fuse(question, {"public": {"evidence": evidence}}, ranks)
                normalized_answer = fuse_normalized_spans(evidence, ranks, normalize)
                correct = [exact_match(candidate["answer"], row["aliases"], normalize=normalize)
                           for candidate in evidence]
                summary.update(questions=1, answered=answer is not None,
                               correct=exact_match(answer, row["aliases"], normalize=normalize),
                               normalized_vote_correct=exact_match(normalized_answer, row["aliases"], normalize=normalize),
                               evidence_spans=len(evidence), oracle_correct=any(correct),
                               oracle_correct_in_top3=any(correct[:3]), oracle_correct_in_top10=any(correct[:10]))
            if index % 100 == 0:
                print(json.dumps({"dataset": args.dataset, "completed": index, "questions": len(rows)}), flush=True)
    write_json(args.output, {
        "phase": "finished", "stage": "development", "dataset": args.dataset,
        "question_sha256": file_sha256(args.questions), "knowledge_sha256": corpus_hash,
        "title_index_sha256": file_sha256(args.titles), "cache_sha256": file_sha256(args.cache),
        "neural_parameters": reader.parameters, "reader_sha256": file_sha256(args.reader / "model.safetensors"),
        "peak_cuda_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else 0,
        "seconds": perf_counter() - began, "results": totals,
        "provenance": capture(("evaluation/open_qa_span_budget.py", "runtime/open_qa.py",
                               "evaluation/open_qa_candidate_fusion.py", "runtime/open_qa_titles.py")),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("nq_open", "trivia_qa"), required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    for name in ("questions", "knowledge", "titles", "cache", "reader", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    study(parser.parse_args())


if __name__ == "__main__":
    main()
