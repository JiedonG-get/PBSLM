"""Compare contextual directed edge proposals on the frozen document partition."""

import argparse
from collections import defaultdict
from itertools import islice
from pathlib import Path
import gzip
import json
import random
import resource
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import torch

from evaluation.coded_risk import risk_upper
from evaluation.graph_relation_documents import (
    DATA_HASHES, REVISION, THRESHOLDS, annotations, assess_chains, load_splits, measure_edges, sentence_mentions,
)
from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json, quantiles
from models.file_hash import file_sha256
from models.graph_relation_encoder import BGE_WEIGHTS, ContextRelationModel, RelationEncoder


def encoded_documents(encoder, documents):
    indexed = [(doc_index, sentence, pair) for doc_index, (_, doc) in enumerate(documents)
               for sentence, pair in sentence_mentions(doc)]
    encoded = encoder.embed([record[2] for record in indexed])
    position = 0
    for document_idx, _ in enumerate(documents):
        start = position
        while position < len(indexed) and indexed[position][0] == document_idx:
            position += 1
        batches = islice(encoded, position - start)
        yield ((sentence, edges, values) for (_, sentence, _), (edges, values)
               in zip(indexed[start:position], batches, strict=True))


def training_features(encoder, documents, relations, seed):
    rng = random.Random(seed)
    columns = {relation: column for column, relation in enumerate(relations)}
    features, targets = [], []
    for (_, document), encoded in zip(documents, encoded_documents(encoder, documents), strict=True):
        gold = annotations(document, relations)
        known = {(head, tail) for head, _, tail in gold}
        labels = defaultdict(list)
        for (head, relation, tail), evidence in gold.items():
            for sentence in evidence:
                labels[sentence, head, tail].append(columns[relation])
        for sentence, edges, values in encoded:
            rows = []
            for index, (head, tail) in enumerate(edges):
                positive = labels.get((sentence, head, tail))
                if positive or ((head, tail) not in known and rng.random() < .15):
                    rows.append(index)
                    row = torch.zeros(len(relations), dtype=torch.uint8)
                    row[positive or []] = 1
                    targets.append(row)
            if rows:
                features.append(values[rows].half())
    return torch.cat(features), torch.stack(targets)


def train(encoder, documents, relations, seed, epochs):
    torch.manual_seed(seed)
    features, labels = training_features(encoder, documents, relations, seed)
    model = ContextRelationModel(encoder.width, relations).to(encoder.device)
    losses = fit_features(model, features, labels, encoder.device, seed, epochs, learning_rate=.001)
    return model.eval(), losses, len(labels)


def fit_features(model, features, labels, device, seed, epochs, *, learning_rate):
    rng = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    model.train()
    losses = []
    for _ in range(epochs):
        total = 0.
        for indices in torch.randperm(len(labels), generator=rng).split(256):
            x = features[indices].to(device, dtype=torch.float32)
            y = labels[indices].to(device, dtype=torch.float32)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
        losses.append(total / len(labels))
    model.eval()
    return losses


@torch.inference_mode()
def score(encoder, model, docs):
    results, timings = [], []
    for (_, document), encoded in zip(docs, encoded_documents(encoder, docs), strict=True):
        started = perf_counter_ns()
        predictions = {}
        for sentence, edges, values in encoded:
            logits = model(values.to(encoder.device))
            for (head, tail), row in zip(edges, logits.sigmoid().cpu().tolist(), strict=True):
                for relation, probability in zip(model.relations, row, strict=True):
                    edge = head, relation, tail
                    if edge not in predictions or predictions[edge][0] < probability:
                        predictions[edge] = (probability, sentence)
        results.append((annotations(document, model.relations), predictions))
        timings.append(perf_counter_ns() - started)
    return results, timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline-report", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    baseline = json.loads(args.baseline_report.read_bytes())
    seed, relations = baseline["seed"], baseline["relations"]
    selected = load_splits(args.data, baseline["document_counts"], seed)
    args.output.mkdir(parents=True, exist_ok=False)
    partitions = {name: [idx for idx, _ in docs] for name, docs in selected.items()}
    atomic_json(args.output / "partitions.json", partitions)
    if file_sha256(args.output / "partitions.json") != baseline["partitions_sha256"]:
        raise ValueError("contextual experiment differs from frozen document partition")
    encoder = RelationEncoder(args.encoder, args.device)
    if encoder.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(encoder.device)
    model, losses, fit_count = train(encoder, selected["train"], relations, seed, args.epochs)
    print("trained directed head", fit_count, "rows", flush=True)
    dev, _ = score(encoder, model, selected["dev"])
    test, timings = score(encoder, model, selected["test"])
    thresholds = (*THRESHOLDS, .995, .999)
    development = {cut: measure_edges(dev, cut) for cut in thresholds}
    threshold = max(development, key=lambda cut: (development[cut]["f1"], cut))
    with TemporaryDirectory(dir=args.output) as folder:
        chains, audits = assess_chains(Path(folder), test, selected["test"], relations, threshold, seed)
    positive = [row for row in audits if row["expected"] is not None and row["prediction"] is not None]
    chains["positive_wrong_upper_95"] = risk_upper(sum(row["prediction"] != row["expected"] for row in positive),
                                                   len(positive), .05)
    weights = args.output / "contextual.pt"
    torch.save(model.checkpoint(threshold), weights)
    paths = args.output / "chains.json.gz"
    with gzip.GzipFile(filename=str(paths), mode="wb", mtime=0) as output:
        output.write(json.dumps(audits, separators=(",", ":")).encode())
    atomic_json(args.output / "report.json", {
        "phase": "complete", "dataset_revision": REVISION, "input_sha256": DATA_HASHES, "seed": seed,
        "relations": relations, "partitions_sha256": file_sha256(args.output / "partitions.json"),
        "encoder_checkpoint_sha256": BGE_WEIGHTS,
        "encoder_parameters": sum(parameter.numel() for parameter in encoder.model.parameters()),
        "head_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "head_bytes": weights.stat().st_size, "head_sha256": file_sha256(weights),
        "encoder_bytes": sum(path.stat().st_size for path in args.encoder.iterdir() if not path.name.endswith(".transfer.json")),
        "fit_pairs": fit_count, "epoch_losses": losses, "threshold": threshold,
        "dev_edges": development, "test_edges": measure_edges(test, threshold), "test_chains": chains,
        "predictions_sha256": file_sha256(paths), "device": str(encoder.device),
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(encoder.device) if encoder.device.type == "cuda" else 0,
        "propose_timing_per_document": quantiles(timings),
        "provenance": capture(("evaluation/graph_relation_contextual.py", "evaluation/graph_relation_documents.py",
                               "models/graph_relation_encoder.py", "runtime/graph_association.py")),
    })


if __name__ == "__main__":
    main()
