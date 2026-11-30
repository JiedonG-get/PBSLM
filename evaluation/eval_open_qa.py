"""Freeze offline retrieval and a small reader on NQ Open or TriviaQA questions."""

import argparse
from functools import partial
import gzip
import json
from math import exp
from pathlib import Path
import resource
import shutil
from time import perf_counter

import torch

from evaluation.coded_risk import risk_upper
from evaluation.open_qa_cache import RetrievalCache, RetrievalWorkers
from evaluation.open_qa_data import (CALIBRATION_QUESTIONS, question_texts, questions,
                                     reserve_questions)
from evaluation.open_qa_metrics import calibrate, measure
from evaluation.provenance import capture
from models.duplex_lm import file_sha256
from runtime.open_qa import (ExtractiveReader, LexicalKnowledge, NativeExtractiveReader,
                             benchmark_normalizer, normalized)
from runtime.open_qa_titles import TitleLookup, merge_passages
from training.train_duplex_text import write_json


def selective_gate_passes(metrics, error_upper_95):
    return (metrics["coverage"] >= .2 and metrics["answered_error_rate"] is not None
            and metrics["answered_error_rate"] <= .01 and error_upper_95 is not None
            and error_upper_95 <= .01)


def frozen_run(directory, manifest, data):
    metadata = directory / "manifest.json"
    frozen = directory / "frozen-questions.jsonl.gz"
    comparable = dict(manifest)
    comparable["provenance"] = manifest["provenance"]["source_sha256_at_capture"]
    if metadata.exists():
        previous = json.loads(metadata.read_bytes())
        provenance = previous.get("provenance", {}).get("source_sha256_at_capture")
        if any(previous.get(key) != value for key, value in comparable.items() if key != "provenance") or provenance != comparable["provenance"]:
            raise ValueError("existing evaluation uses different model, questions, knowledge or retrieval")
        if file_sha256(frozen) != previous["frozen_question_sha256"]:
            raise ValueError("existing frozen question data differs from its registered hash")
        with gzip.open(frozen, "rt", encoding="utf-8") as stream:
            if [json.loads(line) for line in stream] != data:
                raise ValueError("the question order or split differs from the frozen run")
        return previous
    with gzip.open(frozen, "wt", encoding="utf-8") as stream:
        for item in data:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    manifest["frozen_question_sha256"] = file_sha256(frozen)
    write_json(metadata, manifest)
    return manifest


def completed_batches(directory, data):
    rows = []
    parts = sorted(directory.glob("*.jsonl.gz"))
    for part in parts:
        if part.name != f"{len(rows):06d}.jsonl.gz":
            raise ValueError("saved assessment batches do not form a prefix")
        with gzip.open(part, "rt", encoding="utf-8") as stream:
            subset = [json.loads(line) for line in stream]
        expected = data[len(rows):len(rows) + len(subset)]
        observed = [{key: row[key] for key in ("id", "question", "aliases", "split")} for row in subset]
        if not subset or observed != expected:
            raise ValueError("saved predictions do not match the frozen questions")
        rows.extend(subset)
    return rows


def save_batch(directory, first, rows):
    path = directory / f"{first:06d}.jsonl.gz"
    pending = path.with_suffix(".partial")
    with gzip.open(pending, "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    pending.replace(path)


def model_files(directory):
    return tuple(path for path in directory.iterdir() if path.is_file()
                 and path.suffix in (".json", ".txt", ".safetensors", ".bin") and not path.name.endswith(".transfer.json"))


def frozen_files(paths):
    return {path.name: {"bytes": path.stat().st_size, "sha256": file_sha256(path)} for path in paths}


def answer_with_fusion(reader, question, passages, *, evidence_limit=3, spans_per_passage=1):
    from evaluation.open_qa_candidate_fusion import fuse

    prediction = reader.answer(question, passages, evidence_limit=len(passages) * spans_per_passage,
                               spans_per_passage=spans_per_passage)
    ranks = {item["id"]: position for position, item in enumerate(passages, 1)}
    answer, agreement = fuse(question, {"reader": prediction}, ranks)
    if answer is None:
        return prediction
    evidence = sorted(prediction["evidence"], key=lambda entry: entry["answer"] != answer)[:evidence_limit]
    margin = evidence[0]["margin"]
    confidence = 1 / (1 + exp(-max(-60., min(60., margin))))
    return {**prediction, "answer": answer, "margin": margin, "confidence": confidence,
            "agreement": agreement, "evidence": evidence}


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
    parser.add_argument("--reserved-calibration-questions", type=Path)
    parser.add_argument("--test-exclusions", type=Path, action="append", default=[])
    parser.add_argument("--calibration-limit", type=int, default=CALIBRATION_QUESTIONS)
    parser.add_argument("--retrieval-cache", type=Path)
    parser.add_argument("--passage-reranker", type=Path)
    parser.add_argument("--title-index", type=Path)
    parser.add_argument("--answer-fusion", action="store_true")
    parser.add_argument("--spans-per-passage", type=int, default=1)
    parser.add_argument("--evidence-limit", type=int, default=3)
    parser.add_argument("--retrieval-pool", type=int, default=40)
    parser.add_argument("--retrieval-workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.top_k, args.calibration_limit, args.retrieval_workers) < 1 or args.limit < 0 or args.limit and not args.development:
        parser.error("top-k must be positive; limiting questions is a development option")
    if args.rerank and args.focused_retrieval:
        parser.error("choose one retrieval policy")
    if args.calibration_questions is not None and args.reserved_calibration_questions is not None:
        parser.error("choose a question pool or a preselected calibration file")
    if args.passage_reranker and args.retrieval_pool < args.top_k:
        parser.error("the reranker pool must cover the reader's top-k")
    if args.title_index and (args.passage_reranker or args.rerank or args.focused_retrieval):
        parser.error("title merging expects an unmodified BM25 passage pool")
    if not 1 <= args.spans_per_passage <= 5 or not 1 <= args.evidence_limit <= 40:
        parser.error("use at most five distinct spans per passage and forty retained evidence spans")
    args.output.mkdir(parents=True, exist_ok=args.resume)
    if (args.output / "report.json").exists():
        raise ValueError("the frozen evaluation already finished")
    torch.set_num_threads(2)
    data = questions(args.questions, args.dataset)
    if args.reserved_calibration_questions is not None:
        calibration_data = questions(args.reserved_calibration_questions, args.dataset)
        if len(calibration_data) != args.calibration_limit:
            raise ValueError("preselected calibration file does not match the declared question count")
        test_texts = {normalized(item["question"]) for item in data}
        calibration_texts = {normalized(item["question"]) for item in calibration_data}
        if test_texts & calibration_texts:
            raise ValueError("preselected calibration questions overlap official validation")
        data = [*({**item, "split": "calibration"} for item in calibration_data),
                *({**item, "split": "test"} for item in data)]
    elif args.calibration_questions is not None:
        calibration_pool = questions(args.calibration_questions, args.dataset)
        calibration_data = reserve_questions(calibration_pool, data, args.calibration_limit)
        data = [*calibration_data, *({**item, "split": "test"} for item in data)]
    if args.limit:
        data = sorted(data, key=lambda item: str(item["id"]))[:args.limit]
    test_exclusion_texts = {normalized(text) for path in args.test_exclusions
                           for text in question_texts(path)}
    test_exclusion_hashes = [{"file": path.name, "sha256": file_sha256(path)}
                             for path in args.test_exclusions]
    knowledge = LexicalKnowledge(args.knowledge)
    if args.reader_kind == "native":
        if args.tokenizer is None:
            parser.error("native reading requires the matching tokenizer")
        reader = NativeExtractiveReader(args.reader, args.tokenizer, device=args.device)
        reader_files = (args.reader, args.tokenizer)
    else:
        reader = ExtractiveReader(args.reader, device=args.device)
        reader_files = model_files(args.reader)
    passage_reranker = None
    initial_limit = args.top_k
    total_params = reader.parameters
    reranker_files = {}
    if args.passage_reranker is not None:
        from runtime.open_qa_reranker import PassageReranker

        passage_reranker = PassageReranker(args.passage_reranker, device=args.device)
        initial_limit = args.retrieval_pool
        total_params += passage_reranker.parameters
        reranker_files = frozen_files(model_files(args.passage_reranker))
    if total_params >= 100_000_000:
        raise ValueError(f"the complete QA stack has {total_params:,} parameters, exceeding the limit")
    calibration_partition = ("globally_preselected_from_training_questions"
                             if args.reserved_calibration_questions is not None
                             else "independent_training_questions"
                             if args.calibration_questions is not None
                             else "sha256(dataset:id) modulo 10, 0..3 calibration, 4..9 test")
    knowledge_sha256 = file_sha256(args.knowledge)
    manifest = {"dataset": args.dataset, "stage": "development" if args.development else "held_out",
                "question_sha256": file_sha256(args.questions), "knowledge_sha256": knowledge_sha256,
                "reader_files": frozen_files(reader_files), "reranker_files": reranker_files,
                "neural_parameters": total_params, "reader_parameters": reader.parameters,
                "top_k": args.top_k, "retrieval_pool": initial_limit,
                "retrieval_workers": args.retrieval_workers,
                "question_partition": calibration_partition,
                "calibration_question_sha256": (file_sha256(args.reserved_calibration_questions)
                                                if args.reserved_calibration_questions is not None else
                                                file_sha256(args.calibration_questions)
                                                if args.calibration_questions is not None else None),
                "calibration_limit": args.calibration_limit if (args.calibration_questions is not None
                                                                  or args.reserved_calibration_questions is not None) else None,
                "test_exclusion_hashes": test_exclusion_hashes,
                "rerank": args.rerank,
                "focused_retrieval": args.focused_retrieval,
                "answer_fusion": args.answer_fusion,
                "spans_per_passage": args.spans_per_passage,
                "evidence_limit": args.evidence_limit,
                "title_index": {"sha256": file_sha256(args.title_index), "bytes": args.title_index.stat().st_size}
                               if args.title_index else None,
                "reader_kind": args.reader_kind,
                "answer_normalization": "dataset_standard",
                "scope": "offline retrieval on the declared knowledge file; source lineage distinguishes native and external readers",
                "device": args.device,
                "provenance": capture(("evaluation/eval_open_qa.py", "evaluation/open_qa_data.py", "evaluation/open_qa_cache.py",
                                       "evaluation/open_qa_metrics.py", "runtime/open_qa.py", "runtime/open_qa_reranker.py",
                                       "evaluation/open_qa_candidate_fusion.py", "runtime/open_qa_titles.py"))}
    manifest = frozen_run(args.output, manifest, data)
    parts = args.output / "batches"
    parts.mkdir(exist_ok=True)
    rows = completed_batches(parts, data)
    progress_path = args.output / "status.json"
    previous = json.loads(progress_path.read_bytes()) if progress_path.exists() else {}
    previous_seconds = previous.get("seconds", 0.)
    normalize = benchmark_normalizer(args.dataset)
    began = perf_counter()
    cache = None
    titles = None
    workers = RetrievalWorkers(knowledge, args.retrieval_workers)
    answer = partial(answer_with_fusion, reader) if args.answer_fusion else reader.answer
    try:
        if args.title_index:
            titles = TitleLookup(args.title_index, knowledge_sha256)
        if args.retrieval_cache is not None:
            signature = {key: manifest[key] for key in ("knowledge_sha256", "retrieval_pool", "rerank", "focused_retrieval")}
            signature["runtime_sha256"] = file_sha256(Path(__file__).resolve().parents[1] / "runtime/open_qa.py")
            cache = RetrievalCache(args.retrieval_cache, signature)
        for first in range(len(rows), len(data), 100):
            current = []
            questions_batch = data[first:first + 100]
            retrievals = workers.batch(questions_batch, cache, initial_limit, rerank=args.rerank, focused=args.focused_retrieval)
            for item, (passages, retrieval_seconds, reused) in zip(questions_batch, retrievals, strict=True):
                start = perf_counter()
                if passage_reranker is not None:
                    passages = passage_reranker.rank(item["question"], passages, args.top_k)
                if titles is not None:
                    title_matches = titles.passages(knowledge, item["question"], limit=12)
                    passages = merge_passages(passages, title_matches, args.top_k)
                retrieval_seconds += perf_counter() - start
                read_started = perf_counter()
                prediction = answer(item["question"], passages, evidence_limit=args.evidence_limit,
                                    spans_per_passage=args.spans_per_passage)
                # Evaluation labels are used only after retrieval and reader prediction.
                aliases = [f" {text} " for alias in item["aliases"] if (text := normalize(alias))]
                retrieval_hit = any(any(alias in f" {text} " for alias in aliases)
                                    for text in (normalize(passage["text"]) for passage in passages))
                row = {**item, "prediction": prediction, "retrieval_answer_present": retrieval_hit,
                       "overlaps_declared_fit_questions": normalized(item["question"]) in test_exclusion_texts,
                       "seconds": retrieval_seconds + (perf_counter() - read_started),
                       "retrieval_seconds": retrieval_seconds, "retrieval_reused": reused}
                current.append(row)
            save_batch(parts, first, current)
            if cache is not None:
                cache.commit()
            rows.extend(current)
            progress = {"completed": len(rows), "questions": len(data), "seconds": previous_seconds + perf_counter() - began}
            write_json(args.output / "status.json", {"phase": "running", **progress})
            print(progress, flush=True)
    finally:
        workers.close()
        if cache is not None:
            cache.close()
        if titles is not None:
            titles.close()
        knowledge.close()
    pending = args.output / "predictions.partial"
    with pending.open("wb") as stream:
        for path in sorted(parts.glob("*.jsonl.gz")):
            with path.open("rb") as section:
                shutil.copyfileobj(section, stream)
    pending.replace(args.output / "predictions.jsonl.gz")
    calibration = [row for row in rows if row["split"] == "calibration"]
    testing = [row for row in rows if row["split"] == "test"]
    unseen_fit = [row for row in testing if not row["overlaps_declared_fit_questions"]]
    selected = calibrate(calibration, dataset=args.dataset)
    raw = measure(testing, dataset=args.dataset)
    selective = measure(testing, selected["threshold"], minimum_agreement=selected["minimum_agreement"], dataset=args.dataset)
    clean = measure(unseen_fit, dataset=args.dataset)
    selective_clean = measure(unseen_fit, selected["threshold"],
                              minimum_agreement=selected["minimum_agreement"], dataset=args.dataset)
    selective_error_upper_95 = (risk_upper(selective["errors"], selective["answered"], .05)
                                if selective["answered"] else None)
    selective_clean_error_upper_95 = (risk_upper(selective_clean["errors"], selective_clean["answered"], .05)
                                      if selective_clean["answered"] else None)
    report = {"phase": "finished", **manifest, "seconds": previous_seconds + perf_counter() - began,
              "timing_scope": "seconds includes wall time of completed batches; per-question retrieval records worker service time",
              "calibration": selected, "test": raw, "test_unseen_fit": clean,
              "selective_test": selective, "selective_test_unseen_fit": selective_clean,
              "selective_test_error_upper_95": selective_error_upper_95,
              "selective_test_unseen_fit_error_upper_95": selective_clean_error_upper_95,
              "test_fit_overlap_questions": len(testing) - len(unseen_fit),
              "test_retrieval_recall": sum(row["retrieval_answer_present"] for row in testing) / len(testing) if testing else 0.,
              "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
              "peak_cuda_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else 0,
              "retrieval_cache_hits": sum(row["retrieval_reused"] for row in rows),
              "retrieval_seconds": sum(row["retrieval_seconds"] for row in rows),
              "knowledge_bytes": args.knowledge.stat().st_size,
              "passes_exact_match": raw["exact_match"] >= .3 and clean["exact_match"] >= .3,
              "passes_selective": (selective_gate_passes(selective, selective_error_upper_95)
                                   and selective_gate_passes(selective_clean, selective_clean_error_upper_95))}
    write_json(args.output / "report.json", report)
    write_json(args.output / "status.json", {"phase": "finished", "completed": len(rows), "questions": len(data)})
    shutil.rmtree(parts)
    print(report, flush=True)


if __name__ == "__main__":
    main()
