"""Replay staged index visibility over disjoint article sets on held-out questions."""

import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from evaluation.abstract_reader_direct import partitions
from evaluation.dense_memory_index import DenseEncoder
from evaluation.quantize_dense_memory_index import QuantizedDenseIndex
from models.file_hash import file_sha256
from runtime.open_qa import LexicalKnowledge, benchmark_normalizer
from training.train_duplex_text import write_json


STAGES = (("base", 7), ("first_append", 9), ("second_append", 10), ("revert_second_append", 9))


def versions(knowledge, ids):
    buckets = np.empty(len(ids), dtype=np.uint8)
    pairs = knowledge.database.execute("SELECT p.id,d.digest FROM passages p JOIN documents d ON d.id=p.document ORDER BY p.id")
    groups = {}
    for i, ((identifier, digest), expected) in enumerate(zip(pairs, ids, strict=True)):
        if identifier != expected:
            raise ValueError("index rows do not match the source article layout")
        if digest not in groups:
            groups[digest] = int.from_bytes(sha256(f"pbs-adaptive-growth:{digest}".encode()).digest()[:4], "little") % 10
        buckets[i] = groups[digest]
    return buckets


@torch.inference_mode()
def search(index, queries, buckets):
    queries = queries.to(index.device, index.dtype) @ index.query_rotation
    selected = {stage: ([], []) for stage, _ in STAGES}
    for start in range(0, len(index.ids), 32768):
        block = index.block(start)
        scores = queries @ block.T
        group = buckets[start:start + len(block)]
        for name, threshold in STAGES:
            option = scores.masked_fill(group[None] >= threshold, -torch.inf).topk(10, dim=1)
            selected[name][0].append(option.values)
            selected[name][1].append(option.indices + start)
    result = {}
    for name, (scored, positions) in selected.items():
        values, ids = torch.cat(scored, dim=1), torch.cat(positions, dim=1)
        best = values.topk(10, dim=1)
        result[name] = index.ids[ids.gather(1, best.indices).cpu().numpy()]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("knowledge", "index", "encoder", "questions", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    started = perf_counter()
    report, audit, groups = partitions(args.questions)
    encoder_hash = file_sha256(args.encoder / "model.safetensors")
    corpus_hash = file_sha256(args.knowledge)
    encoder = DenseEncoder(args.encoder)
    index = QuantizedDenseIndex(args.index, corpus_hash, encoder_hash)
    normalize = benchmark_normalizer(report["dataset"])
    rows = groups["test"]
    counts = {name: Counter() for name, _ in STAGES}
    with closing(LexicalKnowledge(args.knowledge)) as knowledge:
        bucket_positions = versions(knowledge, index.ids)
        buckets = torch.tensor(bucket_positions, device=index.device)
        for start in range(0, len(rows), 64):
            batch = rows[start:start + 64]
            queries = encoder.encode([row["question"] for row in batch], query=True, maximum=72)
            candidates = search(index, queries, buckets)
            if not np.array_equal(candidates["first_append"], candidates["revert_second_append"]):
                raise ValueError("simulated rollback changed the retrieved passage addresses")
            for i, row in enumerate(batch):
                expected = {f" {answer} " for raw in row["aliases"] if (answer := normalize(raw))}
                prior = False
                for stage, threshold in STAGES:
                    ids = candidates[stage][i]
                    if not np.all(bucket_positions[np.searchsorted(index.ids, ids)] < threshold):
                        raise ValueError("retriever exposed a passage from a later version")
                    items = knowledge.passages_by_id([(value, 0.) for value in ids.tolist()])
                    hit = any(any(term in f" {text} " for term in expected) for text in (normalize(item["text"]) for item in items))
                    counts[stage].update(queries=1, hits=hit, newly_found=(not prior and hit), newly_missed=(prior and not hit))
                    prior = hit
            if start % 512 == 0 or start + len(batch) == len(rows):
                print(json.dumps({"completed": start + len(batch), "questions": len(rows), "counts": counts}), flush=True)
    write_json(args.output, {"phase": "finished", "dataset": report["dataset"], "encoder_sha256": encoder_hash,
               "knowledge_sha256": corpus_hash, "question_audit_sha256": audit["prediction_sha256"],
               "index_sha256": file_sha256(args.index / "report.json"),
               "active_passages": {name: int((bucket_positions < threshold).sum()) for name, threshold in STAGES},
               "results": counts, "rollback_exact": True, "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
               "seconds": perf_counter() - started, "scope": "fixed-codebook visibility replay, no updates to encoder parameters"})


if __name__ == "__main__":
    main()
