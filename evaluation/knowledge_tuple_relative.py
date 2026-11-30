"""Calibrate a tuple using directional and competing evidence from the document."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from evaluation.graph_relation_contextual import score
from evaluation.graph_relation_documents import load_splits
from evaluation.knowledge_tuple_scoring import summarize
from evaluation.open_qa_evidence_calibration import fit
from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json
from models.file_hash import file_sha256
from models.graph_relation_encoder import ContextRelationModel


FEATURES = (
    "support_logit", "reverse_margin", "relation_margin", "object_margin",
    "subject_margin", "subject_mention_count", "overlap_count", "directly_mentioned",
)


def logit(value):
    clipped = max(1e-6, min(1 - 1e-6, value))
    return np.log(clipped / (1 - clipped))


def case_features(document, annotated, predicted):
    by_address, by_pair, incoming = defaultdict(list), defaultdict(list), defaultdict(list)
    for (subject, relation, target), (probability, _) in predicted.items():
        by_address[subject, relation].append((probability, target))
        by_pair[subject, target].append((probability, relation))
        incoming[relation, target].append((probability, subject))
    for index in (by_address, by_pair, incoming):
        for key, rows in index.items():
            index[key] = sorted(rows, reverse=True)[:2]
    mentions = [set(mention["sent_id"] for mention in spans) for spans in document["vertexSet"]]
    for (subject, relation, target), (probability, sentence) in predicted.items():
        def margin(competitors, key):
            competing = next((other for other, identity in competitors if identity != key), .001)
            return logit(probability) - logit(competing)

        reversed_score = predicted.get((target, relation, subject), (.001, None))[0]
        available = mentions[subject - 1] & mentions[target - 1]
        values = [logit(probability), logit(probability) - logit(reversed_score),
                  margin(by_pair[subject, target], relation), margin(by_address[subject, relation], target),
                  margin(incoming[relation, target], subject), len(mentions[subject - 1]),
                  len(available), int(sentence in available)]
        yield values, int(sentence in annotated.get((subject, relation, target), ()))


def matrices(scorer, documents):
    evaluated, _ = score(scorer.encoder, scorer.classifier, documents)
    rows = [case_features(doc, gold, predicted)
            for (_, doc), (gold, predicted) in zip(documents, evaluated, strict=True)]
    feature_rows, labels = zip(*(entry for values in rows for entry in values), strict=True)
    return np.asarray(feature_rows, dtype=np.float32), np.asarray(labels, dtype=np.float32)


def train_and_test(training, testing, *, columns):
    values, supported = training
    selected, labels = testing
    mean, scale, weights = fit(values[:, columns], supported)
    logits = np.clip(weights[0] + ((selected[:, columns] - mean) / scale) @ weights[1:], -30, 30)
    probabilities = torch.from_numpy(1 / (1 + np.exp(-logits))).float()
    truth = torch.as_tensor(1 - labels, dtype=torch.long)
    return {"coefficients": weights.tolist(), "mean": mean.tolist(), "scale": scale.tolist(),
            "metrics": summarize(torch.stack((probabilities, 1 - probabilities), dim=1), truth)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "baseline", "encoder", "checkpoint", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    base = json.loads(args.baseline.read_bytes())
    partitions = load_splits(args.data, base["document_counts"], base["seed"])
    started = perf_counter()
    scorer, _ = ContextRelationModel.load(args.checkpoint, args.encoder, args.device)
    # Use only development documents to fit both probability models.
    train, heldout = (matrices(scorer, partitions[part]) for part in ("dev", "test"))
    results = {"score_only": train_and_test(train, heldout, columns=(0,)),
               "relative_scores": train_and_test(train, heldout, columns=tuple(range(len(FEATURES))))}
    atomic_json(args.output / "report.json", {"phase": "complete", "feature_names": FEATURES,
                "development_candidates": len(train[1]), "heldout_candidates": len(heldout[1]),
                "model_sha256": file_sha256(args.checkpoint), "baseline_sha256": file_sha256(args.baseline),
                "elapsed_seconds": perf_counter() - started,
                "outcomes": results, "provenance": capture(("evaluation/knowledge_tuple_relative.py",
                                                            "evaluation/graph_relation_contextual.py"))})


if __name__ == "__main__":
    main()
