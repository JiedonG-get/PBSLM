"""Check exact evidence payload retrieval without a lexical index."""

import argparse
from contextlib import closing
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from evaluation.abstract_reader_direct import partitions
from evaluation.dense_memory_index import DenseEncoder
from evaluation.quantized_code_search import DirectCodeIndex
from models.file_hash import file_sha256
from runtime.open_qa import LexicalKnowledge
from training.train_duplex_text import write_json


def audit(args):
    torch.set_num_threads(2)
    receipt = json.loads(args.conversion.read_bytes())
    if not receipt["payload_only"] or receipt["packed_bytes"] != args.payload.stat().st_size:
        raise ValueError("paged file does not match its conversion receipt")
    corpus = file_sha256(args.knowledge)
    encoder_hash = file_sha256(args.encoder / "model.safetensors")
    encoder = DenseEncoder(args.encoder)
    index = DirectCodeIndex(args.index, corpus, encoder_hash)
    report, source_receipt, groups = partitions(args.questions)
    timings = {"original": [], "paged": []}
    actual_passages = 0
    rows = groups["test"]
    with closing(LexicalKnowledge(args.knowledge)) as original, closing(LexicalKnowledge(args.payload)) as paged:
        for start in range(0, len(rows), 64):
            questions = rows[start:start + 64]
            query = encoder.encode([row["question"] for row in questions], query=True, maximum=72)
            ids, scores = index.search(query, args.depth)
            addresses = list(zip(ids.ravel().tolist(), scores.ravel().tolist(), strict=True))
            evidence = {}
            stores = (("original", original), ("paged", paged))
            if start // 64 % 2:
                stores = stores[::-1]
            for name, store in stores:
                begin = perf_counter()
                evidence[name] = store.passages_by_id(addresses)
                timings[name].append(1000 * (perf_counter() - begin) / len(questions))
            if evidence["original"] != evidence["paged"]:
                raise ValueError(f"retrieved evidence changes at question offset {start}")
            actual_passages += len(addresses)
    vectors = sum(item["bytes"] for item in index.meta["files"].values())
    return {"phase": "finished", "dataset": report["dataset"], "queries": len(rows), "depth": args.depth,
            "verified_retrieved_passages": actual_passages, "exact_retrieval_payloads": True,
            "source_question_sha256": source_receipt["prediction_sha256"], "source_knowledge_sha256": corpus,
            "payload_sha256": file_sha256(args.payload), "retrieval_index_sha256": file_sha256(args.index / "report.json"),
            "payload_bytes": args.payload.stat().st_size, "vector_index_bytes": vectors,
            "combined_bytes": args.payload.stat().st_size + vectors, "source_lexical_bytes": args.knowledge.stat().st_size,
            "passage_read_ms_per_query_batch_median": {name: median(values) for name, values in timings.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("knowledge", "payload", "conversion", "encoder", "index", "questions", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--depth", type=int, default=20)
    args = parser.parse_args()
    if args.depth < 1:
        parser.error("depth must be positive")
    write_json(args.output, audit(args))


if __name__ == "__main__":
    main()
