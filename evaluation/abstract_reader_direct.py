"""Train an independent passage-to-answer reader on the sampled Wikipedia index."""

import argparse
from contextlib import closing
import gzip
import json
from pathlib import Path
from shutil import disk_usage
from time import perf_counter

import numpy as np
import torch

from evaluation.abstract_reader_study import Group, MODES, audited_rows, fit, pack, quantize, row_features, scores
from evaluation.cache_abstract_reader_evidence import frozen_questions, signature
from evaluation.open_qa_cache import RetrievalCache
from evaluation.open_qa_candidate_calibration import candidate_calibration_partition
from evaluation.provenance import capture
from models.file_hash import file_sha256
from runtime.abstract_spans import propose
from runtime.open_qa import LexicalKnowledge, benchmark_normalizer, normalized
from training.train_duplex_text import write_json


def partitions(folder):
    report, audit, evidence = audited_rows(folder)
    rows = frozen_questions(folder)
    with gzip.open(evidence, "rt", encoding="utf-8") as stream:
        exclusions = {str(row["id"]) for row in map(json.loads, stream)
                      if row["split"] == "test" and row["overlaps_declared_fit_questions"]}
    groups = {"fit": [], "cert": [], "test": []}
    for row in rows:
        if row["split"] == "calibration":
            key = candidate_calibration_partition(normalized(row["question"]))
        elif row["split"] == "test":
            if str(row["id"]) in exclusions:
                continue
            key = "test"
        else:
            raise ValueError("unexpected split in frozen questions")
        groups[key].append(row)
    identities = [{normalized(row["question"]) for row in group} for group in groups.values()]
    if any(not part for part in identities) or len(set.union(*identities)) != sum(map(len, identities)):
        raise ValueError("fitting, certification, and test must be disjoint")
    return report, audit, groups


def extract(rows, knowledge, cache, normalize, limit):
    for index, row in enumerate(rows, 1):
        question = row["question"]
        passages = cache.lookup(knowledge, question)
        if passages is None:
            raise ValueError("retrieval must complete before the candidate audit")
        prediction = propose(question, passages, limit)
        aliases = [f" {text} " for alias in row["aliases"] if (text := normalize(alias))]
        retrieval_hit = any(any(alias in f" {text} " for alias in aliases)
                            for text in (normalize(passage["text"]) for passage in passages))
        yield row_features({**row, "prediction": prediction, "retrieval_answer_present": retrieval_hit}, normalize)
        if index % 512 == 0 or index == len(rows):
            print(json.dumps({"encoded": index, "questions": len(rows)}), flush=True)


def save_group(path, group):
    pending = path.with_suffix(".pending.npz")
    np.savez_compressed(pending, offsets=group.offsets, features=group.features, labels=group.labels,
                        original=group.original, retrieval_hit=group.retrieval_hit, **group.codes)
    pending.replace(path)


def read_group(path, rows):
    with np.load(path) as arrays:
        return Group([normalized(row["question"]) for row in rows], arrays["offsets"], arrays["features"],
                     {field: arrays[field] for field in ("abstract", "lexical")}, arrays["labels"],
                     arrays["original"], arrays["retrieval_hit"])


def build_groups(args, groups, normalize):
    retrieval = signature(args.knowledge)
    expected = {
        "retrieval": retrieval, "cache_sha256": file_sha256(args.cache), "limit": args.limit,
        "questions_sha256": file_sha256(args.questions / "frozen-questions.jsonl.gz"),
        "sources": capture(("evaluation/abstract_reader_direct.py", "runtime/abstract_spans.py",
                             "evaluation/abstract_reader_study.py", "runtime/abstract_reader.py"))["source_sha256_at_capture"],
    }
    receipt = args.output / "features.json"
    if receipt.is_file() and json.loads(receipt.read_bytes()) != expected:
        raise ValueError("resume arguments differ from the frozen direct reader run")
    write_json(receipt, expected)
    results = {}
    with (closing(LexicalKnowledge(args.knowledge)) as knowledge,
          closing(RetrievalCache(args.cache, retrieval)) as cache):
        for name, rows in groups.items():
            path = args.output / f"{name}-features.npz"
            if not path.exists():
                if disk_usage(args.output).free < 10 * (1 << 30):
                    raise RuntimeError("direct features reached the disk headroom reserve")
                save_group(path, pack(extract(rows, knowledge, cache, normalize, args.limit)))
            results[name] = read_group(path, rows)
    return results, expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("questions", "knowledge", "cache", "output"):
        parser.add_argument(f"--{path}", required=True, type=Path)
    parser.add_argument("--limit", default=64, choices=(32, 64, 128), type=int)
    parser.add_argument("--seed", type=int, default=457532)
    parser.add_argument("--epochs", type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(2)
    report, audit, source = partitions(args.questions)
    started = perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "report.json").exists():
        raise ValueError("this direct reader study already finished")
    groups, provenance = build_groups(args, source, benchmark_normalizer(report["dataset"]))
    results = {}
    for mode in MODES:
        model, mean, scale = fit(groups["fit"], mode, args.seed, args.epochs)
        weights = quantize(model, mean, scale, args.output / f"{mode}.npz")
        result = scores(groups["fit"], groups["cert"], groups["test"], model, mean, scale)
        results[mode] = {**result, "weights": weights,
                         "parameters": sum(parameter.numel() for parameter in model.parameters())}
        print(json.dumps({"mode": mode, "exact": result["exact"], "oracle": result["candidate_oracle"]}), flush=True)
    write_json(args.output / "report.json", {
        "phase": "finished", "dataset": report["dataset"], "prior_prediction_sha256": audit["prediction_sha256"],
        "features": provenance, "seed": args.seed, "epochs": args.epochs, "gpu_bytes": 0,
        "seconds": perf_counter() - started, "results": results,
    })


if __name__ == "__main__":
    main()
