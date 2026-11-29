"""Compare direct code search against reconstructed embeddings on frozen questions."""

import argparse
from contextlib import closing
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from evaluation.abstract_reader_direct import partitions
from evaluation.dense_memory_index import DenseEncoder
from evaluation.learn_dense_query_adapter import aliases, has_alias
from evaluation.provenance import capture
from evaluation.quantize_dense_memory_index import QuantizedDenseIndex
from evaluation.quantized_code_search import DirectCodeIndex
from models.file_hash import file_sha256
from runtime.open_qa import LexicalKnowledge, benchmark_normalizer
from training.train_duplex_text import write_json


def run(args):
    torch.set_num_threads(2)
    report, prior, groups = partitions(args.questions)
    questions = groups["test"]
    corpus = file_sha256(args.knowledge)
    encoder_hash = file_sha256(args.encoder / "model.safetensors")
    encoder = DenseEncoder(args.encoder)
    normalize = benchmark_normalizer(report["dataset"])
    embedded = []
    for offset in range(0, len(questions), 64):
        embedded.append(encoder.encode([row["question"] for row in questions[offset:offset + 64]], query=True, maximum=72))
    embedded = torch.cat(embedded)
    del encoder
    methods = (("reconstructed", QuantizedDenseIndex), ("direct", DirectCodeIndex))
    records = {}
    selections = {}
    for name, factory in methods:
        torch.cuda.empty_cache()
        index = factory(args.index, corpus, encoder_hash)
        index.search(embedded[:args.batch], limit=10)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        elapsed, answers = [], []
        for batch in embedded.split(args.batch):
            begin = perf_counter()
            identifiers, _ = index.search(batch, limit=10)
            elapsed.append(perf_counter() - begin)
            answers.append(identifiers)
        search_memory = torch.cuda.max_memory_allocated()
        results = np.concatenate(answers)
        counts = {"top1": 0, "top5": 0, "top10": 0}
        with closing(LexicalKnowledge(args.knowledge)) as knowledge:
            for row, identifiers in zip(questions, results, strict=True):
                expected = aliases(row, normalize)
                passages = knowledge.passages_by_id([(identifier, 0.) for identifier in identifiers.tolist()])
                checks = [has_alias(item["text"], expected, normalize) for item in passages]
                for limit in (1, 5, 10):
                    counts[f"top{limit}"] += any(checks[:limit])
        records[name] = {"answer_passage_hits": counts, "peak_search_gpu_bytes": search_memory,
                         "total_search_seconds": sum(elapsed), "batch_median_ms": 1000 * median(elapsed)}
        selections[name] = results
        del index
        print(json.dumps({"method": name, **records[name]}), flush=True)
    left, right = selections["reconstructed"], selections["direct"]
    count = len(questions)
    write_json(args.output, {"phase": "finished", "dataset": report["dataset"], "queries": count, "batch": args.batch,
               "top1_equal": int((left[:, 0] == right[:, 0]).sum()),
               "top10_overlap": sum(len(set(a).intersection(b)) for a, b in zip(left, right, strict=True)) / (count * 10),
               "benchmark_source_sha256": prior["prediction_sha256"], "knowledge_sha256": corpus, "encoder_sha256": encoder_hash,
               "index_receipt_sha256": file_sha256(args.index / "report.json"), "results": records,
               "scope": "warm search with precomputed queries and concurrently running training jobs",
               "provenance": capture(("evaluation/audit_direct_code_search.py", "evaluation/quantized_code_search.py"))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("knowledge", "index", "encoder", "questions", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("batch size must be positive")
    run(args)


if __name__ == "__main__":
    main()
