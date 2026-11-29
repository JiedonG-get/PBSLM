"""Measure the relation-coded pointer on identical frozen BM25 evidence."""

import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import torch

from evaluation.abstract_reader_direct import partitions
from evaluation.cache_abstract_reader_evidence import signature
from evaluation.open_qa_cache import RetrievalCache
from evaluation.open_qa_evidence_calibration import study
from evaluation.provenance import capture
from models.file_hash import file_sha256
from runtime.open_qa import LexicalKnowledge, benchmark_normalizer, exact_match
from runtime.slot_pointer_reader import SlotPointerReader
from training.train_duplex_text import write_json


def evaluate(rows, knowledge, cache, reader, normalize, name):
    confidence, correct, eligible = [], [], []
    counts = Counter()
    for first in range(0, len(rows), 24):
        batch = rows[first:first + 24]
        questions = [item["question"] for item in batch]
        evidence = [cache.lookup(knowledge, question) for question in questions]
        if any(item is None for item in evidence):
            raise ValueError("fixed passage cache is incomplete")
        for row, sources, prediction in zip(batch, evidence, reader.batch(questions, evidence), strict=True):
            aliases = row["aliases"]
            labels = {text for alias in aliases if (text := normalize(alias))}
            gold_in_source = any(any(f" {label} " in f" {text} " for label in labels)
                                 for text in (normalize(passage["text"]) for passage in sources))
            gold_span = any(normalize(span["answer"]) in labels for span in prediction["evidence"])
            is_correct = exact_match(prediction["answer"], aliases, normalize=normalize)
            supplied = prediction["answer"] is not None
            confidence.append(prediction["margin"] if supplied else -np.inf)
            correct.append(is_correct)
            eligible.append(supplied)
            counts.update(questions=1, exact=is_correct, can_answer=supplied, retrieval_oracle=gold_in_source,
                          candidate_oracle=gold_span)
        if first % 480 == 0 or first + len(batch) == len(rows):
            print(json.dumps({"split": name, "progress": first + len(batch), "total": len(rows), "counts": counts}), flush=True)
    return tuple(np.asarray(array) for array in (confidence, correct, eligible)), counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("questions", "knowledge", "cache", "reader", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--calibration-preview", type=int, metavar="N")
    args = parser.parse_args()
    if args.calibration_preview is not None and args.calibration_preview < 1:
        parser.error("a calibration preview must include at least one question")
    torch.set_num_threads(2)
    started = perf_counter()
    report, _, source = partitions(args.questions)
    reader_hash = file_sha256(args.reader)
    reader = SlotPointerReader(args.reader, device=args.device)
    if reader_hash != file_sha256(args.reader):
        raise ValueError("reader weights changed during evaluation setup")
    if reader.parameters >= 100_000_000:
        raise ValueError("parameter budget exceeded")
    normalize = benchmark_normalizer(report["dataset"])
    counts, scores = {}, {}
    retrieval = signature(args.knowledge)
    with (closing(LexicalKnowledge(args.knowledge)) as knowledge,
          closing(RetrievalCache(args.cache, retrieval)) as cache):
        keys = ("fit",) if args.calibration_preview else ("fit", "cert", "test")
        for key in keys:
            items = source[key][:args.calibration_preview]
            scores[key], counts[key] = evaluate(items, knowledge, cache, reader, normalize, key)
    risk = None
    if not args.calibration_preview:
        fitting, cert, test = scores["fit"], scores["cert"], scores["test"]
        risk = study(fitting[0][fitting[2]], cert[0], test[0], cert[1:], test[1:])
    result = {
        "phase": "finished", "dataset": report["dataset"], "stage": "calibration_preview" if args.calibration_preview else "heldout",
        "questions_sha256": file_sha256(args.questions / "frozen-questions.jsonl.gz"), "retrieval": retrieval,
        "cache_sha256": file_sha256(args.cache), "reader_steps": reader.steps, "reader_sha256": reader_hash,
        "parameters": reader.parameters, "counts": counts, "risk": risk, "device": args.device,
        "gpu_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else 0,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, "seconds": perf_counter() - started,
        "provenance": capture(("runtime/slot_pointer.py", "runtime/slot_pointer_reader.py", "evaluation/eval_slot_pointer.py")),
    }
    write_json(args.output, result)


if __name__ == "__main__":
    main()
