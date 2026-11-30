"""Train a compact verifier against hard negatives from the same document."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import torch

from evaluation.graph_relation_contextual import encoded_documents
from evaluation.graph_relation_documents import annotations, load_splits
from evaluation.knowledge_tuple_scoring import calibrate_binary, summarize
from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json
from models.file_hash import file_sha256
from models.graph_relation_encoder import ContextRelationModel


def examples(proposer, docs, *, retain):
    relations = tuple(proposer.classifier.relations)
    all_vectors, all_labels, index = [], [], []
    for (doc_id, document), encoded in zip(docs, encoded_documents(proposer.encoder, docs), strict=True):
        gold = annotations(document, relations)
        strongest = {}
        for sentence, edges, vectors in encoded:
            if not edges:
                continue
            with torch.no_grad():
                scores = proposer.classifier(vectors.to(proposer.encoder.device)).cpu()
            for row_id, (head, tail) in enumerate(edges):
                for column in scores[row_id].topk(min(4, len(relations))).indices.tolist():
                    edge = head, relations[column], tail
                    value = float(scores[row_id, column])
                    key = (*edge, sentence)
                    previous = strongest.get(key)
                    if previous is None or value > previous[0]:
                        strongest[key] = value, vectors[row_id].half(), column
        maximum_by_edge = defaultdict(list)
        for item, value in strongest.items():
            maximum_by_edge[item[:3]].append((item, value))
        for edge, candidates in maximum_by_edge.items():
            ranked = sorted(candidates, key=lambda item: (-item[1][0], item[0][-1]))[:retain]
            margin = ranked[0][1][0] - ranked[1][1][0] if len(ranked) > 1 else 0.
            for (head, relation, tail, sentence), (value, vector, column) in ranked:
                features = torch.zeros((len(relations) + 2,), dtype=torch.float16)
                features[column] = 1.
                features[-2:] = torch.tensor((value, margin))
                all_vectors.append(torch.cat((vector, features)))
                all_labels.append(sentence in gold.get(edge, ()))
                index.append((doc_id, head, relation, tail, sentence))
    return torch.stack(all_vectors), torch.tensor(all_labels), index


def train(training, steps, device):
    values, truth, _ = training
    good = truth.nonzero().flatten()
    bad = (~truth).nonzero().flatten()
    if not min(len(good), len(bad)):
        raise ValueError("both supported and unverified candidates are required")
    torch.manual_seed(471569)
    rng = torch.Generator().manual_seed(673497)
    model = torch.nn.Sequential(torch.nn.LayerNorm(values.shape[1]), torch.nn.Linear(values.shape[1], 128),
                                torch.nn.GELU(), torch.nn.Dropout(.15), torch.nn.Linear(128, 1)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0006)
    for step in range(steps):
        subset = torch.cat((good[torch.randint(len(good), (128,), generator=rng)],
                            bad[torch.randint(len(bad), (384,), generator=rng)]))
        inputs = values[subset].to(device, dtype=torch.float32)
        expected = truth[subset].to(device, dtype=torch.float32)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(inputs).flatten(), expected)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if (step + 1) % 300 == 0:
            print(step + 1, float(loss.detach()), flush=True)
    return model.eval()


@torch.inference_mode()
def predict(model, values, device):
    return torch.cat([model(batch.to(device, dtype=torch.float32)).flatten().cpu() for batch in values.split(2048)])


def report(scores, targets):
    labels = targets.long()
    order = scores.argsort(descending=True)
    ranked = labels[order].float()
    average_precision = float((ranked.cumsum(0) / torch.arange(1, len(order) + 1) * ranked).sum() / ranked.sum())
    return {"average_precision": average_precision,
            "scores": summarize(torch.stack((scores, 1 - scores), dim=1), 1 - labels)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "baseline", "encoder", "checkpoint", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("provide a positive step count")
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    baseline = json.loads(args.baseline.read_bytes())
    partitions = load_splits(args.data, baseline["document_counts"], baseline["seed"])
    proposer, _ = ContextRelationModel.load(args.checkpoint, args.encoder, args.device)
    device = proposer.encoder.device
    training = examples(proposer, partitions["dev"][::2], retain=2)
    fitted = train(training, args.steps, device)
    calibration = examples(proposer, partitions["dev"][1::2], retain=2)
    heldout = examples(proposer, partitions["test"], retain=2)
    results = {}
    for variant in ("original", "new_verifier"):
        if variant == "original":
            base = calibration[0][:, -2].float()
            actual = heldout[0][:, -2].float()
        else:
            base = predict(fitted, calibration[0], device)
            actual = predict(fitted, heldout[0], device)
        gain, bias = calibrate_binary(list(zip(base.sigmoid().tolist(), (1 - calibration[1].long()).tolist(), strict=True)))
        results[variant] = {"calibration": {"gain": gain, "bias": bias},
                            **report((gain * actual + bias).sigmoid(), heldout[1])}
    weights = args.output / "verifier.pt"
    torch.save({"format": "pbslm.document_sentence_verifier.v1", "state": fitted.cpu().state_dict(),
                "relation_checkpoint_sha256": file_sha256(args.checkpoint),
                "calibration": results["new_verifier"]["calibration"]}, weights)
    atomic_json(args.output / "report.json", {"phase": "complete", "parameters": sum(p.numel() for p in fitted.parameters()),
                "input_candidate_policy": "top four relations per evidence sentence; keep top two sentences per directed tuple",
                "counts": {name: {"candidates": len(data[1]), "supported": int(data[1].sum())}
                           for name, data in (("fit", training), ("calibration", calibration), ("test", heldout))},
                "weights_sha256": file_sha256(weights), "baseline_sha256": file_sha256(args.baseline),
                "results": results, "elapsed_seconds": perf_counter() - started,
                "provenance": capture(("evaluation/knowledge_tuple_sentence.py", "models/graph_relation_encoder.py"))})


if __name__ == "__main__":
    main()
