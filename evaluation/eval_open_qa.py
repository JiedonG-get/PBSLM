"""Freeze offline retrieval and a small reader on NQ Open or TriviaQA questions."""

import argparse
from hashlib import sha256
import gzip
import json
from pathlib import Path
import resource
from time import perf_counter

import pyarrow.parquet as pq
import torch

from evaluation.open_qa_metrics import calibrate, measure
from evaluation.provenance import capture
from models.duplex_lm import file_sha256
from runtime.open_qa import ExtractiveReader, LexicalKnowledge, NativeExtractiveReader, normalized
from training.train_duplex_text import write_json


def questions(path, dataset):
    rows = []
    for index, item in enumerate(pq.read_table(path).to_pylist()):
        if dataset == "nq_open":
            aliases = item["answer"]
        else:
            aliases = list(dict.fromkeys([item["answer"]["value"], *item["answer"]["aliases"]]))
        identity = item.get("question_id", sha256(item["question"].encode()).hexdigest())
        bucket = int.from_bytes(sha256((dataset + ":" + str(identity)).encode()).digest()[:4], "little") % 10
        rows.append({"id": identity, "question": item["question"], "aliases": aliases,
                     "split": "calibration" if bucket < 4 else "test"})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--dataset", choices=("nq_open", "trivia_qa"), required=True)
    parser.add_argument("--knowledge", type=Path, required=True)
    parser.add_argument("--reader", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--reader-kind", choices=("external", "native"), default="external")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--focused-retrieval", action="store_true")
    parser.add_argument("--calibration-questions", type=Path)
    parser.add_argument("--calibration-limit", type=int, default=8192)
    args = parser.parse_args()
    if args.top_k < 1 or args.calibration_limit < 1 or args.limit < 0 or args.limit and not args.development:
        parser.error("top-k must be positive; limiting questions is a development option")
    if args.rerank and args.focused_retrieval:
        parser.error("choose one retrieval policy")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    data = questions(args.questions, args.dataset)
    if args.calibration_questions is not None:
        heldout_text = {normalized(item["question"]) for item in data}
        calibration_data = questions(args.calibration_questions, args.dataset)
        development_ids = {str(item["id"]) for item in sorted(calibration_data, key=lambda item: str(item["id"]))[:128]}
        calibration_data = [item for item in calibration_data if normalized(item["question"]) not in heldout_text
                            and str(item["id"]) not in development_ids]
        calibration_data.sort(key=lambda item: sha256(("reserved-qa-calibration:" + str(item["id"])).encode()).digest())
        calibration_data = [{**item, "split": "calibration"} for item in calibration_data[:args.calibration_limit]]
        data = [*calibration_data, *({**item, "split": "test"} for item in data)]
    if args.limit:
        data = sorted(data, key=lambda item: str(item["id"]))[:args.limit]
    knowledge = LexicalKnowledge(args.knowledge)
    if args.reader_kind == "native":
        if args.tokenizer is None:
            parser.error("native reading requires the matching tokenizer")
        reader = NativeExtractiveReader(args.reader, args.tokenizer, device=args.device)
        reader_files = (args.reader, args.tokenizer)
    else:
        reader = ExtractiveReader(args.reader, device=args.device)
        reader_files = tuple(path for path in args.reader.iterdir() if path.is_file())
    manifest = {"dataset": args.dataset, "stage": "development" if args.development else "held_out",
                "question_sha256": file_sha256(args.questions), "knowledge_sha256": file_sha256(args.knowledge),
                "reader_files": {path.name: {"bytes": path.stat().st_size, "sha256": file_sha256(path)}
                                 for path in reader_files},
                "neural_parameters": reader.parameters, "top_k": args.top_k,
                "question_partition": "independent training questions for calibration, full validation for test"
                                      if args.calibration_questions is not None else "sha256(dataset:id) modulo 10, 0..3 calibration, 4..9 test",
                "calibration_question_sha256": file_sha256(args.calibration_questions) if args.calibration_questions is not None else None,
                "calibration_limit": args.calibration_limit if args.calibration_questions is not None else None,
                "rerank": args.rerank,
                "focused_retrieval": args.focused_retrieval,
                "reader_kind": args.reader_kind,
                "scope": "offline retrieval on the declared knowledge file; source lineage distinguishes native and external readers",
                "provenance": capture(("evaluation/eval_open_qa.py", "evaluation/open_qa_metrics.py", "runtime/open_qa.py"))}
    write_json(args.output / "manifest.json", manifest)
    with gzip.open(args.output / "frozen-questions.jsonl.gz", "wt", encoding="utf-8") as stream:
        for item in data:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    manifest["frozen_question_sha256"] = file_sha256(args.output / "frozen-questions.jsonl.gz")
    write_json(args.output / "manifest.json", manifest)
    rows = []
    began = perf_counter()
    try:
        with gzip.open(args.output / "predictions.jsonl.gz", "wt", encoding="utf-8") as records:
            for index, item in enumerate(data):
                start = perf_counter()
                passages = knowledge.retrieve(item["question"], args.top_k, rerank=args.rerank,
                                              focused=args.focused_retrieval)
                prediction = reader.answer(item["question"], passages)
                # Evaluation labels are used only after retrieval and reader prediction.
                aliases = [normalized(alias) for alias in item["aliases"]]
                retrieval_hit = any(any(alias in normalized(passage["text"]) for alias in aliases if alias) for passage in passages)
                row = {**item, "prediction": prediction, "retrieval_answer_present": retrieval_hit,
                       "seconds": perf_counter() - start}
                rows.append(row)
                records.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                if index % 100 == 0:
                    records.flush()
                    write_json(args.output / "status.json", {"phase": "running", "completed": index + 1,
                               "questions": len(data), "seconds": perf_counter() - began})
                    print({"completed": index + 1, "questions": len(data), "seconds": perf_counter() - began}, flush=True)
    finally:
        knowledge.close()
    calibration = [row for row in rows if row["split"] == "calibration"]
    testing = [row for row in rows if row["split"] == "test"]
    selected = calibrate(calibration)
    raw = measure(testing)
    selective = measure(testing, selected["threshold"], minimum_agreement=selected["minimum_agreement"])
    report = {"phase": "finished", **manifest, "seconds": perf_counter() - began,
              "calibration": selected, "test": raw, "selective_test": selective,
              "test_retrieval_recall": sum(row["retrieval_answer_present"] for row in testing) / len(testing) if testing else 0.,
              "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
              "peak_cuda_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else 0,
              "knowledge_bytes": args.knowledge.stat().st_size,
              "passes_exact_match": raw["exact_match"] >= .3,
              "passes_selective": selective["coverage"] >= .2 and selective["answered_error_rate"] is not None
                                   and selective["answered_error_rate"] <= .01}
    write_json(args.output / "report.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
