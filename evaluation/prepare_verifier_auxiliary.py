"""Build extra verifier supervision from a separate DPR training split."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from time import perf_counter

import pyarrow.parquet as pq
import torch

from evaluation.provenance import capture
from models.file_hash import file_sha256
from runtime.open_qa import ExtractiveReader, normalized
from training.train_duplex_text import write_json


def trim(answer, text, start, end):
    low, high = max(0, start - 240), min(len(text), end + 240)
    return answer, text[low:high], start - low, end - low


def run(args):
    torch.set_num_threads(2)
    groups = {}
    held_out = set()
    for source in args.exclusions:
        with gzip.open(source / "predictions.jsonl.gz", "rt", encoding="utf-8") as stream:
            held_out.update(normalized(row["question"]) for row in map(json.loads, stream))
    stats = Counter()
    for part in pq.ParquetFile(args.parquet).iter_batches(columns=["id", "question", "context", "answers"]):
        for row in part.to_pylist():
            question = row["question"]
            key = normalized(question)
            if key in held_out:
                stats["excluded_benchmark_records"] += 1
                continue
            item = groups.setdefault(key, {"question": question, "positive": [], "negative_passages": []})
            description = row["answers"]
            text = row["context"]
            for answer, start in zip(description["text"], description["answer_start"], strict=True):
                end = start + len(answer)
                if 0 <= start < end <= len(text) and text[start:end] == answer:
                    item["positive"].append(trim(answer, text, start, end))
            if not description["text"]:
                item["negative_passages"].append({"text": text, "id": 0, "title": "", "source": "auxiliary", "score": 0.})
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    reader = ExtractiveReader(args.reader, device="cuda")
    started = perf_counter()
    pending = args.output.with_suffix(".pending")
    with gzip.open(pending, "wt", encoding="utf-8") as stream:
        for item in groups.values():
            if not item["positive"] or not item["negative_passages"]:
                continue
            correct = {normalized(evidence[0]) for evidence in item["positive"]}
            negatives = reader.answer(item["question"], item["negative_passages"][:2], maximum_tokens=256,
                                      spans_per_passage=2, evidence_limit=4)["evidence"]
            wrong = [trim(entry["answer"], entry["text"], *entry["offset"]) for entry in negatives
                     if normalized(entry["answer"]) and normalized(entry["answer"]) not in correct]
            if not wrong:
                continue
            stream.write(json.dumps({"question": item["question"], "positive": item["positive"][:4], "negative": wrong},
                                    ensure_ascii=False) + "\n")
            stats["prepared_questions"] += 1
            if stats["prepared_questions"] % 1000 == 0:
                print(json.dumps(dict(stats)), flush=True)
    pending.replace(args.output)
    write_json(args.output.with_name("report.json"), {"phase": "finished", "counts": dict(stats),
               "source_sha256": file_sha256(args.parquet), "examples_sha256": file_sha256(args.output),
               "exclusion_sha256": [file_sha256(path / "predictions.jsonl.gz") for path in args.exclusions],
               "reader_weight_sha256": file_sha256(args.reader / "model.safetensors"),
               "seconds": perf_counter() - started, "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
               "provenance": capture(("evaluation/prepare_verifier_auxiliary.py", "runtime/open_qa.py"))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--exclusions", type=Path, nargs="+", required=True)
    parser.add_argument("--reader", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
