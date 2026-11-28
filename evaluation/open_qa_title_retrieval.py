"""Compare entity-title lookup and BM25 over the same immutable evidence corpus."""

import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from time import perf_counter

import torch

from evaluation.open_qa_candidate_fusion import fuse
from evaluation.open_qa_data import questions
from evaluation.provenance import capture
from models.file_hash import file_sha256
from runtime.open_qa import ExtractiveReader, LexicalKnowledge, benchmark_normalizer, exact_match
from runtime.open_qa_titles import TitleLookup, compile_titles
from training.train_duplex_text import write_json


def merge(first, second, limit):
    scores = {}
    for family in (first, second):
        for rank, passage in enumerate(family, 1):
            identity = passage["id"]
            score, _ = scores.get(identity, (0., passage))
            scores[identity] = score + 1 / (8 + rank), passage
    return [item for _, item in sorted(scores.values(), key=lambda pair: (-pair[0], pair[1]["id"]))[:limit]]


def study(args):
    torch.set_num_threads(2)
    corpus_hash = file_sha256(args.knowledge)
    if not args.titles.exists():
        pending = args.titles.with_suffix(".pending")
        with closing(LexicalKnowledge(args.knowledge)) as corpus, closing(sqlite3.connect(pending)) as index:
            compile_titles(corpus, index, corpus_hash)
        pending.replace(args.titles)
    rows = [row for row in questions(args.questions, args.dataset) if row["split"] == "test"]
    normalize = benchmark_normalizer(args.dataset)
    reader = ExtractiveReader(args.reader, device="cuda")
    totals = {name: Counter() for name in ("bm25_10", "title_10", "hybrid_10", "bm25_40", "hybrid_40")}
    began = perf_counter()
    with (closing(LexicalKnowledge(args.knowledge)) as corpus,
          closing(TitleLookup(args.titles, corpus_hash)) as titles,
          closing(sqlite3.connect(args.cache.resolve().as_uri() + "?mode=ro", uri=True)) as cache):
        signature = json.loads(cache.execute("SELECT signature FROM metadata").fetchone()[0])
        if signature["knowledge_sha256"] != corpus_hash or signature["retrieval_pool"] != 40:
            raise ValueError("retrieval comparison requires the existing corpus and candidate pool")
        for index, row in enumerate(rows, 1):
            question = row["question"]
            (raw,) = cache.execute("SELECT passages FROM evidence WHERE question=?", (question,)).fetchone()
            bm25 = corpus.passages_by_id(json.loads(raw))
            start = perf_counter()
            title = titles.passages(corpus, question, limit=12)
            title_time = perf_counter() - start
            pools = (bm25[:10], title[:10], merge(bm25, title, 10), bm25, merge(bm25, title, 40))
            # Labels are used only after title lookup and candidate selection.
            aliases = [f" {text} " for alias in row["aliases"] if (text := normalize(alias))]
            for name, passages in zip(totals, pools, strict=True):
                prediction = reader.answer(question, passages, evidence_limit=len(passages))
                ranks = {item["id"]: position for position, item in enumerate(passages, 1)}
                selected, _ = fuse(question, {"public": prediction}, ranks)
                hits = any(any(alias in f" {text} " for alias in aliases)
                           for text in (normalize(passage["text"]) for passage in passages))
                totals[name].update(questions=1, alias_in_passages=hits, answered=prediction["answer"] is not None,
                                    correct=exact_match(prediction["answer"], row["aliases"], normalize=normalize),
                                    fused_correct=exact_match(selected, row["aliases"], normalize=normalize))
            totals["title_10"].update(lookup_seconds=title_time)
            if index % 32 == 0:
                print({"dataset": args.dataset, "completed": index, "questions": len(rows)}, flush=True)
    write_json(args.output, {
        "phase": "finished", "stage": "development", "dataset": args.dataset,
        "question_sha256": file_sha256(args.questions), "knowledge_sha256": corpus_hash,
        "title_index_sha256": file_sha256(args.titles), "title_index_bytes": args.titles.stat().st_size,
        "neural_parameters": reader.parameters, "reader_sha256": file_sha256(args.reader / "model.safetensors"),
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(), "seconds": perf_counter() - began,
        "results": totals,
        "provenance": capture(("evaluation/open_qa_title_retrieval.py", "runtime/open_qa_titles.py",
                               "evaluation/open_qa_candidate_fusion.py", "runtime/open_qa.py")),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("nq_open", "trivia_qa"), required=True)
    for name in ("questions", "knowledge", "titles", "cache", "reader", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    study(parser.parse_args())


if __name__ == "__main__":
    main()
