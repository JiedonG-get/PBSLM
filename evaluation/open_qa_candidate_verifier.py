"""Test whether learned evidence verification improves matched answer selection."""

import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from time import perf_counter

import torch

from evaluation.coded_risk import risk_upper
from evaluation.open_qa_candidate_fusion import fuse
from evaluation.open_qa_data import questions
from evaluation.provenance import capture
from models.file_hash import file_sha256
from runtime.open_qa import ExtractiveReader, LexicalKnowledge, benchmark_normalizer, exact_match, normalized
from runtime.open_qa_reranker import PassageReranker
from training.train_duplex_text import write_json


def run(args):
    torch.set_num_threads(2)
    knowledge_hash = file_sha256(args.knowledge)
    reader = ExtractiveReader(args.reader, device="cuda")
    verifier = PassageReranker(args.verifier, device="cuda")
    parameters = reader.parameters + verifier.parameters
    if parameters >= 100_000_000:
        raise ValueError("reader and verifier exceed the combined parameter budget")
    normalize = benchmark_normalizer(args.dataset)
    inputs = [row for row in questions(args.questions, args.dataset) if row["split"] == "test"]
    options = ("highest_span", "source_fusion", "verified_span", "verified_source_fusion")
    measurements = {name: Counter() for name in options}
    started = perf_counter()
    with closing(LexicalKnowledge(args.knowledge)) as knowledge, closing(sqlite3.connect(
            args.cache.resolve().as_uri() + "?mode=ro", uri=True)) as cache:
        (signature,) = cache.execute("SELECT signature FROM metadata").fetchone()
        signature = json.loads(signature)
        if (signature.get("knowledge_sha256") != knowledge_hash or signature.get("retrieval_pool") != 40
                or signature.get("rerank") or signature.get("focused_retrieval")):
            raise ValueError("verification requires the same frozen BM25 pool as candidate fusion")
        for index, example in enumerate(inputs, 1):
            question = example["question"]
            (cached,) = cache.execute("SELECT passages FROM evidence WHERE question=?", (question,)).fetchone()
            passages = knowledge.passages_by_id(json.loads(cached))
            ranks = {row["id"]: rank for rank, row in enumerate(passages, 1)}
            prediction = reader.answer(question, passages, evidence_limit=40)
            evidence = prediction["evidence"]
            evidence_scores = verifier.verify(question, evidence)
            verified = [candidate for candidate, logit in zip(evidence, evidence_scores, strict=True) if logit >= 0]
            span = (max(zip(evidence_scores, evidence, strict=True), key=lambda item: item[0])[1]["answer"]
                    if evidence else None)
            outputs = (
                prediction["answer"], fuse(question, {"reader": prediction}, ranks)[0], span,
                fuse(question, {"reader": {"evidence": verified}}, ranks)[0],
            )
            for name, answer in zip(options, outputs, strict=True):
                measurements[name].update(questions=1, answered=answer is not None,
                                          exact=exact_match(answer, example["aliases"], normalize=normalize))
            if index % 32 == 0:
                print({"dataset": args.dataset, "completed": index, "questions": len(inputs)}, flush=True)
    results = {}
    for name, counts in measurements.items():
        errors = counts["answered"] - counts["exact"]
        results[name] = {**counts, "errors_among_answered": errors,
                         "development_error_upper": risk_upper(errors, counts["answered"], .05) if counts["answered"] else None}
    write_json(args.output, {
        "phase": "finished", "stage": "development", "dataset": args.dataset, "results": results,
        "parameters": parameters, "reader_parameters": reader.parameters, "verifier_parameters": verifier.parameters,
        "knowledge_sha256": knowledge_hash, "question_sha256": file_sha256(args.questions),
        "reader_sha256": file_sha256(args.reader / "model.safetensors"),
        "verifier_sha256": file_sha256(args.verifier / "model.safetensors"),
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(), "seconds": perf_counter() - started,
        "verification": "weakly supervised question–proposed answer–passage triples; threshold zero fixed before development",
        "provenance": capture(("evaluation/open_qa_candidate_verifier.py", "runtime/open_qa_reranker.py",
                               "evaluation/open_qa_candidate_fusion.py", "runtime/open_qa.py")),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("nq_open", "trivia_qa"), required=True)
    for name in ("questions", "knowledge", "cache", "reader", "verifier", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
