"""Evaluate text-backed reranking of compact passage codes without a full vector index."""

import argparse
from collections import Counter
from contextlib import closing
from pathlib import Path
from time import perf_counter

import torch

from evaluation.abstract_reader_direct import partitions
from evaluation.dense_memory_index import DenseEncoder
from evaluation.learn_dense_query_adapter import aliases, has_alias
from evaluation.provenance import capture
from evaluation.quantized_code_search import DirectCodeIndex
from models.file_hash import file_sha256
from runtime.open_qa import LexicalKnowledge, benchmark_normalizer
from training.train_duplex_text import write_json


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    report, audit, groups = partitions(args.questions)
    rows = groups["test"]
    encoder_hash = file_sha256(args.encoder / "model.safetensors")
    knowledge_hash = file_sha256(args.knowledge)
    encoder = DenseEncoder(args.encoder)
    index = DirectCodeIndex(args.index, knowledge_hash, encoder_hash)
    normalize = benchmark_normalizer(report["dataset"])
    counts = {name: Counter() for name in ("direct", *(str(depth) for depth in args.depths))}
    encoded = Counter()
    started = perf_counter()
    with closing(LexicalKnowledge(args.knowledge)) as knowledge:
        for offset in range(0, len(rows), 16):
            batch = rows[offset:offset + 16]
            queries = encoder.encode([row["question"] for row in batch], query=True, maximum=72)
            ids, _ = index.search(queries, max(args.depths))
            cache_ids = sorted(set(ids.ravel().tolist()))
            evidence = knowledge.passages_by_id([(identity, 0.) for identity in cache_ids])
            records = {item["id"]: item for item in evidence}
            positions = {identity: position for position, identity in enumerate(cache_ids)}
            texts = [f"{item['title']}. {item['text']}" for item in evidence]
            vectors = torch.cat([encoder.encode(texts[first:first + 192]) for first in range(0, len(texts), 192)])
            array = torch.as_tensor([[positions[identity] for identity in selected] for selected in ids.tolist()], device=index.device)
            scores = torch.einsum("bd,bkd->bk", queries, vectors[array])
            orders = {"direct": ids[:, :10].tolist()}
            for depth in args.depths:
                local = scores[:, :depth].topk(10, dim=-1).indices.cpu().numpy()
                orders[str(depth)] = [labels[indices].tolist() for labels, indices in zip(ids, local, strict=True)]
                encoded[str(depth)] += len(set(ids[:, :depth].ravel().tolist()))
            for name, selected in orders.items():
                for row, chosen in zip(batch, selected, strict=True):
                    expected = aliases(row, normalize)
                    found = [has_alias(records[identity]["text"], expected, normalize) for identity in chosen]
                    counts[name].update(queries=1, top1=found[0], top5=any(found[:5]), top10=any(found))
            if offset % 512 == 0 or offset + len(batch) == len(rows):
                print(offset + len(batch), len(rows), counts, flush=True)
    write_json(args.output, {"phase": "finished", "dataset": report["dataset"], "results": counts,
               "passage_encodes_if_reranked_at_each_depth": encoded, "shortlist_depths": args.depths,
               "queries_sha256": audit["prediction_sha256"], "knowledge_sha256": knowledge_hash,
               "index_receipt_sha256": file_sha256(args.index / "report.json"), "encoder_sha256": encoder_hash,
               "peak_gpu_bytes": torch.cuda.max_memory_allocated(), "seconds_all_depths": perf_counter() - started,
               "provenance": capture(("evaluation/audit_code_shortlist.py", "evaluation/quantized_code_search.py"))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("knowledge", "index", "encoder", "questions", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--depths", type=int, nargs="+", default=[20, 40, 64])
    args = parser.parse_args()
    if min(args.depths) < 10:
        parser.error("each shortlist needs at least ten passages")
    run(args)


if __name__ == "__main__":
    main()
