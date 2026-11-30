"""Measure answer passage recall after compressing the learned retrieval index."""

import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
from time import perf_counter

import torch

from evaluation.abstract_reader_direct import partitions
from evaluation.dense_memory_index import DenseEncoder, DenseIndex
from evaluation.quantize_dense_memory_index import QuantizedDenseIndex
from evaluation.scalar_dense_memory_index import ScalarDenseIndex
from models.file_hash import file_sha256
from runtime.open_qa import LexicalKnowledge, benchmark_normalizer
from training.train_duplex_text import write_json


def retrieval(index, encoder, rows, knowledge, normalize):
    counts = Counter()
    begin = perf_counter()
    limit = 10
    for first in range(0, len(rows), 64):
        batch = rows[first:first + 64]
        vectors = encoder.encode([row["question"] for row in batch], query=True, maximum=72)
        identifiers, scores = index.search(vectors, limit)
        for row, selected, strength in zip(batch, identifiers, scores, strict=True):
            expected = {f" {alias} " for answer in row["aliases"] if (alias := normalize(answer))}
            evidence = knowledge.passages_by_id(zip(selected.tolist(), strength.tolist(), strict=True))
            texts = [f" {normalize(p['text'])} " for p in evidence]
            contains = [any(term in text for term in expected) for text in texts]
            counts.update(queries=1, top1=contains[0], top5=any(contains[:5]), top10=any(contains[:10]))
        if first % 512 == 0 or first + len(batch) == len(rows):
            print(json.dumps({"layout": index.meta.get("layout", "fp16"), "progress": first + len(batch),
                              "total": len(rows), "counts": counts}), flush=True)
    return {"counts": counts, "seconds": perf_counter() - begin, "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
            "index_bytes": sum(item["bytes"] for item in index.meta["files"].values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ("questions", "knowledge", "encoder", "original", "quantized", "output"):
        parser.add_argument(f"--{label}", type=Path, required=True)
    parser.add_argument("--scalar", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    report, audit, groups = partitions(args.questions)
    knowledge_hash = file_sha256(args.knowledge)
    encoder_hash = file_sha256(args.encoder / "model.safetensors")
    device = "cuda"
    encoder = DenseEncoder(args.encoder, device)
    normalize = benchmark_normalizer(report["dataset"])
    metrics = {}
    compact = ScalarDenseIndex if args.scalar else QuantizedDenseIndex
    with closing(LexicalKnowledge(args.knowledge)) as knowledge:
        for label, index_class, path in (("fp16", DenseIndex, args.original), ("quantized", compact, args.quantized)):
            torch.cuda.reset_peak_memory_stats()
            index = index_class(path, knowledge_hash, encoder_hash, device)
            metrics[label] = retrieval(index, encoder, groups["test"], knowledge, normalize)
            del index
            torch.cuda.empty_cache()
    write_json(args.output, {"phase": "finished", "dataset": report["dataset"], "question_source_sha256": audit["prediction_sha256"],
               "knowledge_sha256": knowledge_hash, "encoder_sha256": encoder_hash, "metrics": metrics})


if __name__ == "__main__":
    main()
