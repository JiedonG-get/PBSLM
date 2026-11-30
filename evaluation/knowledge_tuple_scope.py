"""Test whether tuple scores track which clause a denial or assertion applies to."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random

import torch

from evaluation.knowledge_lm_data import RELATIONS, names
from evaluation.knowledge_tuple_scoring import fit_temperature, logits_for, summarize
from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json
from models.file_hash import file_sha256
from models.graph_relation_text import bags
from models.tuple_verifier import FORMAT, STATES, TupleVerifier, evidence_features


WRAPPERS = {
    "fit": ("The notes say {a}. {b}.", "{a}; separately, {b}.", "{b}. A reviewer reported that {a}."),
    "calibration": ("Two entries were recorded. {a}. Meanwhile {b}.",),
    "test": ("For clarity, the current file records two observations. {b}. It also says {a}.",
             "The archive contains these separate findings: {a}; in another case, {b}."),
}
DENIALS = {
    "fit": ("It is false that {item}", "There is no evidence for the claim that {item}"),
    "calibration": ("The initial claim that {item} was denied",),
    "test": ("Only the claim that {item} was explicitly rejected", "The assertion that {item} is false"),
}
SEEDS = (631233, 712141, 905089)


def fixture(split, n, seed):
    rng = random.Random(f"evidence-scope:{split}:{seed}")
    pool = names()[{"fit": "train", "calibration": "dev", "test": "test"}[split]]
    rows = []
    for index in range(n):
        x, y, z = rng.sample(pool, 3)
        p, q = rng.sample(RELATIONS, 2)
        desired = (x, p, y)
        distractor = (x, q, z) if index % 2 else (z, p, y)
        a, b = " ".join(desired), " ".join(distractor)
        deny = rng.choice(DENIALS[split])
        wrap = rng.choice(WRAPPERS[split])
        rows.extend((
            ("negative_other_clause", wrap.format(a=a, b=deny.format(item=b)), desired, 0),
            ("negative_own_clause", wrap.format(a=deny.format(item=a), b=b), desired, 1),
            ("same_words_wrong_binding", wrap.format(a=f"{y} {p} {x}", b=b), desired, 2),
        ))
    return rows


def features(rows):
    return [evidence_features(evidence, fields) for _, evidence, fields, _ in rows]


def fit(checkpoint, train, calibration, steps, seed, device):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = TupleVerifier().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    encoded = features(train)
    labels = torch.tensor([row[-1] for row in train])
    for _ in range(steps):
        chosen = rng.sample(range(len(train)), k=96)
        data, offsets = bags([encoded[index] for index in chosen])
        loss = torch.nn.functional.cross_entropy(model(data.to(device), offsets.to(device)), labels[chosen].to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()
    logits = logits_for(model, features(calibration), device)
    truths = torch.tensor([row[-1] for row in calibration])
    temperature = fit_temperature(logits, truths)
    torch.save({"format": FORMAT, "width": 32, "state": model.cpu().state_dict(), "temperature": temperature}, checkpoint)
    return model.to(device), temperature


def measure(model, temperature, rows, device):
    labels = torch.tensor([row[-1] for row in rows])
    probs = (logits_for(model, features(rows), device) / temperature).softmax(dim=1)
    exact = probs.argmax(dim=1) == labels
    counts = Counter()
    errors = Counter()
    for row, correct in zip(rows, exact.tolist(), strict=True):
        counts[row[0]] += 1
        errors[row[0]] += int(not correct)
    passed_pairs = int(exact.view(-1, 3).all(dim=1).sum())
    return {"classes": STATES, "groups": dict(counts), "group_errors": dict(errors), "all_three_correct": passed_pairs,
            **summarize(probs, labels)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=2200)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("provide a positive training budget")
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    baseline, base_temperature = TupleVerifier.load(args.baseline)
    baseline.to(args.device)
    results = {}
    test = fixture("test", 960, 811271)
    for seed in SEEDS:
        training = fixture("fit", 4000, seed)
        calibration = fixture("calibration", 600, seed)
        checkpoint = args.output / f"scope-{seed}.pt"
        model, temp = fit(checkpoint, training, calibration, args.steps, seed, args.device)
        results[str(seed)] = {"temperature": temp, "checkpoint_sha256": file_sha256(checkpoint),
                              "heldout": measure(model, temp, test, args.device)}
        print(seed, results[str(seed)]["heldout"]["correct"], flush=True)
    data = json.dumps(test, separators=(",", ":")).encode()
    (args.output / "heldout.json").write_bytes(data)
    atomic_json(args.output / "report.json", {"phase": "complete", "steps": args.steps, "results": results,
                "baseline": measure(baseline, base_temperature, test, args.device),
                "baseline_sha256": file_sha256(args.baseline), "heldout_sha256": sha256(data).hexdigest(),
                "provenance": capture(("evaluation/knowledge_tuple_scope.py", "models/tuple_verifier.py"))})


if __name__ == "__main__":
    main()
