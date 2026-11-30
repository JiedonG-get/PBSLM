"""Compare fixed answer fusion rules across passages and a parameter-bounded pair of readers."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
from math import fsum
from pathlib import Path
import re
import sqlite3
from time import perf_counter

import torch

from evaluation.open_qa_data import questions
from evaluation.provenance import capture
from models.file_hash import file_sha256
from runtime.open_qa import (ExtractiveReader, LexicalKnowledge, NativeExtractiveReader,
                             benchmark_normalizer, exact_match, normalized, query_terms)
from training.train_duplex_text import write_json


WORD = re.compile(r"[^\W_]+")


def fuse(question, predictions, ranks):
    """Treat repeated reports from one document as a single source per reader."""
    terms = set(query_terms(question))
    masses = defaultdict(dict)
    representatives = {}
    for reader, prediction in predictions.items():
        for index, candidate in enumerate(prediction["evidence"], 1):
            answer = normalized(candidate["answer"])
            if not answer:
                continue
            title = normalized(candidate["title"])
            origin = candidate["offset"][0]
            neighborhood = candidate["text"][max(0, origin - 150):origin + 150].lower()
            context = set(WORD.findall(neighborhood)) | set(WORD.findall(title))
            agreement = len(terms & context) / max(1, len(terms))
            retrieval = ranks[candidate["passage_id"]]
            support = (1 + agreement) / ((3 + index) * (3 + retrieval) ** .5)
            source = reader, title
            masses[answer][source] = max(masses[answer].get(source, 0.), support)
            if answer not in representatives or support > representatives[answer][0]:
                representatives[answer] = support, candidate["answer"]
    if not masses:
        return None, 0
    answer = max(masses, key=lambda item: (fsum(masses[item].values()), item))
    return representatives[answer][1], len({title for _, title in masses[answer]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("nq_open", "trivia_qa"), required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--knowledge", type=Path, required=True)
    parser.add_argument("--retrieval-cache", type=Path, required=True)
    parser.add_argument("--public-reader", type=Path, required=True)
    parser.add_argument("--native-reader", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    knowledge_hash = file_sha256(args.knowledge)
    public = ExtractiveReader(args.public_reader, device="cuda")
    native = NativeExtractiveReader(args.native_reader, args.tokenizer, device="cuda")
    parameters = public.parameters + native.parameters
    if parameters >= 100_000_000:
        raise ValueError("combined reader budget exceeded")
    rows = [row for row in questions(args.questions, args.dataset) if row["split"] == "test"]
    normalize = benchmark_normalizer(args.dataset)
    counts = defaultdict(Counter)
    began = perf_counter()
    with closing(LexicalKnowledge(args.knowledge)) as knowledge, closing(sqlite3.connect(
            args.retrieval_cache.resolve().as_uri() + "?mode=ro", uri=True)) as cache:
        (signature,) = cache.execute("SELECT signature FROM metadata").fetchone()
        signature = json.loads(signature)
        expected = {"knowledge_sha256": knowledge_hash, "retrieval_pool": 40, "rerank": False,
                    "focused_retrieval": False}
        if any(signature.get(key) != value for key, value in expected.items()):
            raise ValueError("candidate fusion requires the frozen BM25 pool")
        for index, row in enumerate(rows, 1):
            question = row["question"]
            cached = cache.execute("SELECT passages FROM evidence WHERE question=?", (question,)).fetchone()
            if cached is None:
                raise ValueError("question does not have frozen retrieval")
            passages = knowledge.passages_by_id(json.loads(cached[0]))
            ranks = {item["id"]: rank for rank, item in enumerate(passages, 1)}
            public_ten = public.answer(question, passages[:10], evidence_limit=10)
            public_forty = public.answer(question, passages, evidence_limit=40)
            native_ten = native.answer(question, passages[:10], evidence_limit=10)
            outputs = {
                "public_top10": (public_ten["answer"], public_ten["agreement"]),
                "public_top40": (public_forty["answer"], public_forty["agreement"]),
                "public_fusion_top10": fuse(question, {"public": public_ten}, ranks),
                "public_fusion_top40": fuse(question, {"public": public_forty}, ranks),
                "joint_fusion_top10": fuse(question, {"public": public_ten, "native": native_ten}, ranks),
                "joint_fusion_top40": fuse(question, {"public": public_forty, "native": native_ten}, ranks),
            }
            for label, (prediction, sources) in outputs.items():
                correct = exact_match(prediction, row["aliases"], normalize=normalize)
                counts[label].update(questions=1, exact=correct, answered=prediction is not None,
                                     sources_at_least_two=sources >= 2, exact_when_two=sources >= 2 and correct)
            if index % 32 == 0:
                print({"dataset": args.dataset, "completed": index, "questions": len(rows)}, flush=True)
    write_json(args.output, {
        "phase": "finished", "stage": "development", "dataset": args.dataset,
        "params_public": public.parameters, "params_native": native.parameters, "params_joint": parameters,
        "public_reader_sha256": file_sha256(args.public_reader / "model.safetensors"),
        "native_reader_sha256": file_sha256(args.native_reader), "retrieval_signature": signature,
        "question_sha256": file_sha256(args.questions), "results": counts,
        "seconds": perf_counter() - began, "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
        "provenance": capture(("evaluation/open_qa_candidate_fusion.py", "runtime/open_qa.py")),
    })


if __name__ == "__main__":
    main()
