"""Fit a compact query transformation with frozen article embeddings and answer-alias supervision."""

import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from evaluation.abstract_reader_direct import partitions
from evaluation.cache_abstract_reader_evidence import signature
from evaluation.dense_memory_index import DenseEncoder, DenseIndex
from evaluation.open_qa_cache import RetrievalCache
from evaluation.provenance import capture
from evaluation.quantize_dense_memory_index import QuantizedDenseIndex
from models.file_hash import file_sha256
from runtime.open_qa import LexicalKnowledge, benchmark_normalizer, normalized
from training.train_duplex_text import write_json


class QueryAdapter(nn.Module):
    def __init__(self, width, rank):
        super().__init__()
        self.reduce = nn.Linear(width, rank)
        self.expand = nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.expand.weight)

    def forward(self, vectors):
        return F.normalize(vectors + .25 * self.expand(F.silu(self.reduce(vectors))), dim=-1)


def aliases(row, normalize):
    return {f" {term} " for raw in row["aliases"] if (term := normalize(raw))}


def has_alias(text, expected, normalize):
    context = f" {normalize(text)} "
    return any(term in context for term in expected)


@torch.inference_mode()
def features(rows, encoder, index, knowledge, cache, normalize):
    dataset = []
    for first in range(0, len(rows), 64):
        batch = rows[first:first + 64]
        queries = encoder.encode([row["question"] for row in batch], query=True, maximum=72)
        dense, _ = index.search(queries, 24)
        for i, (row, candidates) in enumerate(zip(batch, dense, strict=True)):
            lexical = cache.lookup(knowledge, row["question"])
            if lexical is None:
                raise ValueError("frozen lexical cache is incomplete")
            ids = list(dict.fromkeys([*candidates.tolist(), *(item["id"] for item in lexical[:12])]))
            evidence = knowledge.passages_by_id([(k, 0.) for k in ids])
            expected = aliases(row, normalize)
            positive = [has_alias(item["text"], expected, normalize) for item in evidence]
            if any(positive) and not all(positive):
                positions = np.searchsorted(index.ids, ids)
                if not np.array_equal(index.ids[positions], ids):
                    raise ValueError("evidence identifiers differ from the dense index")
                dataset.append((queries[i].cpu().clone(), positions, positive))
    return dataset


def train_batch(adapter, rows, index, optim):
    queries = torch.stack([item[0] for item in rows]).to(index.device)
    batch = len(rows)
    count = max(len(item[1]) for item in rows)
    positions = np.zeros((batch, count), dtype=np.int64)
    allowed = np.zeros((batch, count), dtype=bool)
    targets = np.zeros((batch, count), dtype=bool)
    for i, (_, indices, positive) in enumerate(rows):
        size = len(indices)
        positions[i, :size] = indices
        allowed[i, :size] = True
        targets[i, :size] = positive
    pos = torch.as_tensor(positions, device=index.device)
    adapted = adapter(queries)
    if isinstance(index, QuantizedDenseIndex):
        vectors = index.decode(index.codes[pos]).float()
        projected = adapted @ index.query_rotation.float()
    else:
        vectors = index.vectors[pos].float()
        projected = adapted
    similarity = torch.bmm(vectors, projected[..., None]).squeeze(2) * 20
    spread = similarity.masked_fill(~torch.as_tensor(allowed, device=index.device), -torch.inf).logsumexp(dim=1)
    gold = similarity.masked_fill(~torch.as_tensor(targets, device=index.device), -torch.inf).logsumexp(dim=1)
    loss = (spread - gold).mean() + 4 * (adapted - queries).square().sum(dim=1).mean()
    optim.zero_grad(set_to_none=True)
    loss.backward()
    optim.step()
    return float(loss.detach())


@torch.inference_mode()
def evaluate(rows, index, knowledge, encoder, adapter, normalize):
    tests = {variant: Counter() for variant in ("frozen", "adapted")}
    for first in range(0, len(rows), 64):
        batch = rows[first:first + 64]
        raw = encoder.encode([row["question"] for row in batch], query=True, maximum=72)
        for variant, query in (("frozen", raw), ("adapted", adapter(raw))):
            identifiers, _ = index.search(query, 10)
            for row, ids in zip(batch, identifiers, strict=True):
                expected = aliases(row, normalize)
                evidence = knowledge.passages_by_id([(k, 0.) for k in ids.tolist()])
                matches = [has_alias(item["text"], expected, normalize) for item in evidence]
                tests[variant].update(questions=1, top1=matches[0], top5=any(matches[:5]), top10=any(matches))
    return tests


def keep_validation(question):
    return sha256(f"pbs-adapter-validation:{normalized(question)}".encode()).digest()[0] < 32


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("questions", "knowledge", "lexical-cache", "encoder", "index", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--quantized", action="store_true")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("use a positive fit budget")
    torch.set_num_threads(2)
    torch.manual_seed(820739)
    rng = np.random.default_rng(180471)
    started = perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    report, audit, data = partitions(args.questions)
    normalize = benchmark_normalizer(report["dataset"])
    corpus = signature(args.knowledge)
    encoder_hash = file_sha256(args.encoder / "model.safetensors")
    encoder = DenseEncoder(args.encoder)
    index_type = QuantizedDenseIndex if args.quantized else DenseIndex
    index = index_type(args.index, corpus["knowledge_sha256"], encoder_hash)
    train = [row for row in data["fit"] if not keep_validation(row["question"])]
    validation = [row for row in data["fit"] if keep_validation(row["question"])]
    adapters = {}
    with (closing(LexicalKnowledge(args.knowledge)) as knowledge,
          closing(RetrievalCache(args.lexical_cache, corpus)) as cache):
        training = features(train, encoder, index, knowledge, cache, normalize)
        if not training or not validation:
            raise ValueError("insufficient disjoint training and validation evidence")
        # Inference-mode tensors cannot be saved for backward. Recreate the small query matrix as regular tensors.
        training = [(q.clone(), locations, labels) for q, locations, labels in training]
        model = QueryAdapter(encoder.width, 48).to(index.device)
        optim = torch.optim.AdamW(model.parameters(), lr=.002)
        best = -1
        model_path = args.output / "adapter.pt"
        for step in range(1, args.steps + 1):
            rows = [training[k] for k in rng.integers(len(training), size=48)]
            loss = train_batch(model, rows, index, optim)
            if step == 1 or step % 250 == 0 or step == args.steps:
                score = evaluate(validation, index, knowledge, encoder, model, normalize)
                adapters[str(step)] = {"validation": score, "training_loss": loss}
                print(json.dumps({"step": step, **adapters[str(step)]}), flush=True)
                if score["adapted"]["top10"] > best:
                    best = score["adapted"]["top10"]
                    torch.save({"model": model.state_dict(), "step": step}, model_path)
        state = torch.load(model_path, map_location=index.device, weights_only=True)
        model.load_state_dict(state["model"])
        result = evaluate(data["test"], index, knowledge, encoder, model, normalize)
    write_json(args.output / "report.json", {"phase": "finished", "dataset": report["dataset"],
               "frozen_questions_sha256": audit["prediction_sha256"], "knowledge_sha256": corpus["knowledge_sha256"],
               "encoder_sha256": encoder_hash, "index_sha256": file_sha256(args.index / "report.json"),
               "index_bytes": sum(item["bytes"] for item in index.meta["files"].values()), "quantized": args.quantized,
               "fit_questions": len(train), "usable_fit_questions": len(training), "validation_questions": len(validation),
               "best_step": state["step"], "parameters": sum(p.numel() for p in model.parameters()),
               "adapter_sha256": file_sha256(model_path), "metrics": result, "fit_history": adapters,
               "peak_cuda_bytes": torch.cuda.max_memory_allocated(), "seconds": perf_counter() - started,
               "provenance": capture(("evaluation/learn_dense_query_adapter.py", "evaluation/dense_memory_index.py"))})


if __name__ == "__main__":
    main()
