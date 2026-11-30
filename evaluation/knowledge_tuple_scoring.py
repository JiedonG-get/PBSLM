"""Fit tuple judgments and measure selective verification on disjoint evidence."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import torch

from evaluation.graph_relation_contextual import score as contextual_score
from evaluation.graph_relation_documents import load_splits
from evaluation.knowledge_lm_data import RELATIONS, names
from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json
from models.file_hash import file_sha256
from models.graph_relation_encoder import ContextRelationModel
from models.graph_relation_text import bags
from models.tuple_verifier import FORMAT, STATES, TupleVerifier, evidence_features


TEMPLATES = {
    "train": ("{subject} {relation} {target}.", "A witness confirms that {subject} {relation} {target}.",
              "{target} appears in a record. {subject} {relation} {target}."),
    "dev": ("Yesterday, the report said that {subject} {relation} {target}.",),
    "test": ("Records independently attest that {subject} {relation} {target}.",
             "One entry states the following: {subject} {relation} {target}."),
}
REJECTIONS = {
    "train": ("It is false that {subject} {relation} {target}.", "{subject} never {relation} {target}."),
    "dev": ("The record denies that {subject} {relation} {target}.",),
    "test": ("Contrary to the rumor, {subject} does not in fact {relation} {target}.",),
}
CUTOFFS = (.5, .7, .8, .9, .95, .98, .99)


def synthetic(split, seed, count):
    rng = random.Random(f"tuple:{split}:{seed}")
    pool = [word.replace(" ", "") for word in names()[split]]
    rows = []
    for index in range(count):
        first, second, third = rng.sample(pool, 3)
        relation = rng.choice(RELATIONS)
        unrelated = rng.choice(tuple(item for item in RELATIONS if item != relation))
        fields = first, relation, second
        annotation = {"subject": first, "relation": relation, "target": second}
        # Train excludes one directed predicate arrangement in the two-predicate observation.
        pairs = [(a, b) for a in RELATIONS for b in RELATIONS if a != b]
        withheld = pairs[::3]
        matched = [pair for pair in pairs if pair not in withheld]
        if index % 3 == 0:
            relation, unrelated = rng.choice(withheld if split == "test" else matched)
            fields = first, relation, second
            annotation["relation"] = relation
        text = rng.choice(TEMPLATES[split]).format(**annotation)
        if index % 3 == 0:
            text += f" {second} {unrelated} {third}."
        rejected = rng.choice(REJECTIONS[split]).format(**annotation)
        another = rng.choice(((second, relation, first), (first, unrelated, second), (first, relation, third)))
        rows.extend(((text, fields, 0), (rejected, fields, 1), (text, another, 2)))
    return rows


def logits_for(model, features, device):
    computed = []
    with torch.inference_mode():
        for start in range(0, len(features), 256):
            x, offsets = bags(features[start:start + 256])
            computed.append(model(x.to(device), offsets.to(device)).cpu())
    return torch.cat(computed)


def fit_temperature(logits, targets):
    # Temperature changes confidence while preserving the predicted class.
    return min((.5, .7, .85, 1., 1.25, 1.5, 2., 3., 4.),
               key=lambda candidate: torch.nn.functional.cross_entropy(logits / candidate, targets).item())


def summarize(probs, labels):
    count = len(labels)
    predicted = probs.argmax(dim=-1)
    one_hot = torch.nn.functional.one_hot(labels, probs.shape[-1]).float()
    support = probs[:, 0]
    intervals = []
    for bin_id in range(10):
        mask = (support >= bin_id / 10) & ((support < (bin_id + 1) / 10) if bin_id < 9 else (support <= 1))
        if mask.any():
            intervals.append({"count": int(mask.sum()), "support_score": support[mask].mean().item(),
                              "support_frequency": (labels[mask] == 0).float().mean().item()})
    ece = sum(item["count"] * abs(item["support_frequency"] - item["support_score"]) for item in intervals) / count
    cutoffs = {}
    for cut in CUTOFFS:
        accepted = support >= cut
        erroneous = accepted & (labels != 0)
        cutoffs[str(cut)] = {"accepted": int(accepted.sum()), "false_accepts": int(erroneous.sum()),
                             "contradictions_accepted": int((accepted & (labels == 1)).sum()) if probs.shape[-1] == 3 else 0,
                             "unknown_accepted": int((accepted & (labels == probs.shape[-1] - 1)).sum()),
                             "coverage": accepted.float().mean().item(),
                             "false_accept_rate": erroneous.sum().item() / accepted.sum().item() if accepted.any() else None}
    return {"tuples": count, "correct": int((predicted == labels).sum()),
            "brier": (probs - one_hot).square().sum(dim=-1).mean().item(),
            "support_ece": ece, "bins": intervals, "acceptance": cutoffs,
            "confusion": [[int(((labels == row) & (predicted == col)).sum()) for col in range(probs.shape[-1])]
                          for row in range(probs.shape[-1])]}


def verify_synthetic(root, device, seed, steps):
    data = {split: synthetic(split, seed, count) for split, count in (("train", 4000), ("dev", 500), ("test", 1000))}
    content = json.dumps(data["test"], separators=(",", ":")).encode()
    (root / "synthetic-heldout.json").write_bytes(content)
    features = {split: [evidence_features(evidence, fields) for evidence, fields, _ in rows] for split, rows in data.items()}
    labels = {split: torch.tensor([row[-1] for row in rows]) for split, rows in data.items()}
    rng = random.Random(seed)
    torch.manual_seed(seed)
    model = TupleVerifier().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    for _ in range(steps):
        selection = rng.sample(range(len(data["train"])), 128)
        x, offsets = bags([features["train"][index] for index in selection])
        loss = torch.nn.functional.cross_entropy(model(x.to(device), offsets.to(device)), labels["train"][selection].to(device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    model.eval()
    logits = {split: logits_for(model, features[split], device) for split in ("dev", "test")}
    scale = fit_temperature(logits["dev"], labels["dev"])
    path = root / "tuple-verifier.pt"
    torch.save({"format": FORMAT, "width": model.embeddings.embedding_dim,
                "state": model.cpu().state_dict(), "temperature": scale}, path)
    return {"parameters": sum(parameter.numel() for parameter in model.parameters()), "state_order": STATES,
            "temperature": scale, "steps": steps, "fixture_sha256": sha256(content).hexdigest(),
            "checkpoint_sha256": file_sha256(path),
            "heldout": summarize((logits["test"] / scale).softmax(dim=-1), labels["test"]),
            "heldout_uncalibrated": summarize(logits["test"].softmax(dim=-1), labels["test"])}


def triples(data, picked):
    items = []
    for (index, doc), (gold, predictions) in zip(data, picked, strict=True):
        for edge, (confidence, sentence) in sorted(predictions.items()):
            if sentence in gold.get(edge, ()):
                label = 0
            else:
                label = 1
            items.append((confidence, label, index, edge, sentence))
    return items


def calibrate_binary(rows):
    scores = torch.tensor([row[0] for row in rows]).clamp(1e-6, 1 - 1e-6).logit()
    labels = torch.tensor([row[1] == 0 for row in rows], dtype=torch.float32)
    bias = torch.tensor(0., requires_grad=True)
    gain = torch.tensor(1., requires_grad=True)
    optimizer = torch.optim.LBFGS((bias, gain), max_iter=30, line_search_fn="strong_wolfe")

    def update():
        optimizer.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(scores * gain + bias, labels)
        loss.backward()
        return loss

    optimizer.step(update)
    return gain.item(), bias.item()


def verify_real(args):
    baseline = json.loads(args.baseline.read_bytes())
    picked = load_splits(args.data, baseline["document_counts"], baseline["seed"])
    proposer, _ = ContextRelationModel.load(args.relation_checkpoint, args.encoder, args.device)
    if tuple(proposer.classifier.relations) != tuple(baseline["relations"]):
        raise ValueError("relation checkpoint differs from the audited relation vocabulary")
    datasets = {}
    for fold in ("dev", "test"):
        # Use the fixed document partitions, and stream only the candidate scores and sentence IDs.
        evaluated, _ = contextual_score(proposer.encoder, proposer.classifier, picked[fold])
        datasets[fold] = triples(picked[fold], evaluated)
    gain, bias = calibrate_binary(datasets["dev"])
    scores = torch.tensor([row[0] for row in datasets["test"]]).clamp(1e-6, 1 - 1e-6)
    calibrated = (gain * scores.logit() + bias).sigmoid()
    truth = torch.tensor([row[1] for row in datasets["test"]])
    counts = Counter(row[1] for row in datasets["test"])
    return {"state_order": ["annotated_support", "unverified"], "fitting_tuples": len(datasets["dev"]),
            "documents": {fold: len(picked[fold]) for fold in ("dev", "test")}, "support_counts": dict(counts),
            "calibration": {"gain": gain, "bias": bias},
            "heldout": summarize(torch.stack((calibrated, 1 - calibrated), dim=1), truth),
            "heldout_uncalibrated": summarize(torch.stack((scores, 1 - scores), dim=1), truth),
            "score_checkpoint_sha256": file_sha256(args.relation_checkpoint),
            "scope": "sentence support in Re-DocRED annotations, inactive edges treated as unverified"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--relation-checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=1100)
    parser.add_argument("--seed", type=int, default=577271)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("step count must be positive")
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    synthetic_result = verify_synthetic(args.output, args.device, args.seed, args.steps)
    print("synthetic", synthetic_result["heldout"]["correct"], flush=True)
    real = verify_real(args)
    atomic_json(args.output / "report.json", {"phase": "complete", "synthetic": synthetic_result,
                "documents": real, "elapsed_seconds": perf_counter() - started,
                "provenance": capture(("evaluation/knowledge_tuple_scoring.py", "models/tuple_verifier.py",
                                       "evaluation/graph_relation_contextual.py"))})


if __name__ == "__main__":
    main()
