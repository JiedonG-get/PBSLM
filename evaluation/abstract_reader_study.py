"""Test typed evidence abstraction, lexical controls, and transfer on fixed candidates."""

import argparse
from collections import Counter
from dataclasses import dataclass
import gzip
import json
from math import comb
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from evaluation.open_qa_candidate_calibration import candidate_calibration_partition, candidate_features
from evaluation.open_qa_evidence_calibration import study
from evaluation.provenance import capture
from models.file_hash import file_sha256
from runtime.abstract_reader import encode, feature_index
from runtime.open_qa import benchmark_normalizer, exact_match, normalized
from training.train_duplex_text import write_json


WIDTH = 4096
MODES = ("baseline", "abstract", "lexical", "combined")


@dataclass
class Group:
    identities: list
    offsets: np.ndarray
    features: np.ndarray
    codes: dict
    labels: np.ndarray
    original: np.ndarray
    retrieval_hit: np.ndarray

    def select(self, indices):
        if not len(indices):
            raise ValueError("no fitting questions remain after exclusions")
        lengths = np.diff(self.offsets)[indices]
        rows = np.concatenate([np.arange(self.offsets[i], self.offsets[i + 1]) for i in indices])
        return Group([self.identities[i] for i in indices], np.r_[0, lengths.cumsum()], self.features[rows],
                     {key: value[rows] for key, value in self.codes.items()}, self.labels[rows], self.original[indices],
                     self.retrieval_hit[indices])


def pack(rows):
    identities, lengths, features, labels, original, retrieval = [], [], [], [], [], []
    codes = {key: [] for key in ("abstract", "lexical")}
    for identity, dense, structure, literal, correct, hits in rows:
        identities.append(identity)
        lengths.append(len(dense))
        original.append(correct)
        retrieval.append(hits)
        for (values, label), abstract, lexical in zip(dense, structure, literal, strict=True):
            features.append(values)
            labels.append(label)
            for key, keys in (("abstract", abstract), ("lexical", lexical)):
                pairs = [feature_index(name, WIDTH) for name in sorted(keys)]
                codes[key].append([index * sign for index, sign in pairs])
    packed = {}
    for key, candidates in codes.items():
        array = np.zeros((len(candidates), max(map(len, candidates), default=0)), dtype=np.int16)
        for i, values in enumerate(candidates):
            array[i, :len(values)] = values
        packed[key] = array
    return Group(identities, np.r_[0, np.cumsum(lengths, dtype=np.int64)], np.asarray(features, dtype=np.float32),
                 packed, np.asarray(labels, dtype=bool), np.asarray(original, dtype=bool), np.asarray(retrieval, dtype=bool))


def audited_rows(run):
    report_path = run / "report.json"
    prediction_path = run / "predictions.jsonl.gz"
    report = json.loads(report_path.read_bytes())
    audit = json.loads((run / "independent-audit.json").read_bytes())
    if (not audit["verified"] or not audit["partition_integrity"]
            or audit["report_sha256"] != file_sha256(report_path)
            or audit["prediction_sha256"] != file_sha256(prediction_path)):
        raise ValueError("predictions must match independently audited evidence")
    return report, audit, prediction_path


def row_features(row, normalize):
    dense = list(candidate_features(row, normalize))
    structure, lexical = [], []
    for candidate in row["prediction"]["evidence"]:
        answer = candidate["answer"]
        if not normalize(answer):
            continue
        start, end = candidate["offset"]
        text = candidate["text"]
        if not 0 <= start < end <= len(text) or text[start:end] != answer:
            raise ValueError("candidate address fails exact reconstruction")
        abstract, literal = encode(row["question"], text, answer, start, end, candidate["title"])
        structure.append(abstract)
        lexical.append(literal)
    return (normalized(row["question"]), dense, structure, lexical,
            exact_match(row["prediction"]["answer"], row["aliases"], normalize=normalize), row["retrieval_answer_present"])


def load(run):
    report, audit, path = audited_rows(run)
    groups = {"fit": [], "cert": [], "test": []}
    normalize = benchmark_normalizer(report["dataset"])
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            if row["split"] == "calibration":
                partition = candidate_calibration_partition(normalized(row["question"]))
            elif row["split"] == "test":
                if row["overlaps_declared_fit_questions"]:
                    continue
                partition = "test"
            else:
                raise ValueError("unexpected split in audited evidence")
            groups[partition].append(row_features(row, normalize))
    partitions = [set(row[0] for row in group) for group in groups.values()]
    if any(not partition for partition in partitions) or len(set.union(*partitions)) != sum(map(len, partitions)):
        raise ValueError("abstraction fit, certification, and test must remain disjoint")
    return report, audit, {key: pack(value) for key, value in groups.items()}


class SpanRanker(nn.Module):
    def __init__(self, count, mode):
        super().__init__()
        self.fields = ("abstract", "lexical") if mode == "combined" else (() if mode == "baseline" else (mode,))
        self.dense = nn.Linear(count, 1)
        self.codes = nn.ParameterDict({field: nn.Parameter(torch.zeros(WIDTH + 1)) for field in self.fields})

    def forward(self, features, codes):
        result = self.dense(features).squeeze(-1)
        for field in self.fields:
            encoded = codes[field].long()
            result = result + (self.codes[field][encoded.abs()] * encoded.sign()).sum(dim=-1)
        return result


def tensors(group, mean, scale):
    return torch.from_numpy((group.features - mean) / scale), {key: torch.from_numpy(array) for key, array in group.codes.items()}


def fit(group, mode, seed, epochs):
    mean = group.features.mean(axis=0)
    scale = np.maximum(group.features.std(axis=0), .03)
    features, codes = tensors(group, mean, scale)
    labels = torch.from_numpy(group.labels)
    torch.manual_seed(seed)
    model = SpanRanker(len(mean), mode)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.08)
    rng = np.random.default_rng(seed)
    lengths = np.diff(group.offsets)
    valid_questions = np.flatnonzero(lengths)
    for _ in range(epochs):
        order = rng.permutation(valid_questions)
        for start in range(0, len(order), 96):
            batch = order[start:start + 96]
            slots = np.arange(lengths[batch].max())[None, :]
            available = torch.from_numpy(slots < lengths[batch, None])
            positions = group.offsets[batch, None] + slots
            positions = torch.from_numpy(np.where(available.numpy(), positions, 0))
            scores = model(features[positions], {field: codes[field][positions] for field in model.fields})
            matches = labels[positions] & available
            loss = F.binary_cross_entropy_with_logits(scores[available], matches[available].float(),
                                                       pos_weight=scores.new_tensor(3.))
            useful = matches.any(dim=1)
            if useful.any():
                all_scores = scores[useful].masked_fill(~available[useful], -torch.inf)
                correct_scores = all_scores.masked_fill(~matches[useful], -torch.inf)
                loss = loss + (all_scores.logsumexp(dim=1) - correct_scores.logsumexp(dim=1)).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval(), mean, scale


@torch.inference_mode()
def predict(group, model, mean, scale):
    features, codes = tensors(group, mean, scale)
    chunks = []
    for start in range(0, len(features), 2048):
        batch = slice(start, start + 2048)
        chunks.append(model(features[batch], {field: codes[field][batch] for field in model.fields}))
    values = torch.cat(chunks).numpy() if chunks else np.empty(0)
    length = len(group.original)
    peaks = np.full(length, -np.inf)
    correct = np.zeros(length, dtype=bool)
    oracle = np.zeros(length, dtype=bool)
    eligible = np.diff(group.offsets) > 0
    ties = 0
    for index in np.flatnonzero(eligible):
        start, end = group.offsets[index:index + 2]
        local = values[start:end]
        chosen = int(local.argmax())
        peaks[index] = local[chosen]
        correct[index] = group.labels[start + chosen]
        oracle[index] = group.labels[start:end].any()
        ties += (local == local[chosen]).sum() > 1
    return peaks, correct, eligible, oracle, int(ties)


def paired(candidate, baseline):
    up, down = int((candidate & ~baseline).sum()), int((baseline & ~candidate).sum())
    changed = up + down
    return {"gains": up, "losses": down, "p_two_sided": min(1., 2 * sum(comb(changed, k) / (2 ** changed)
                                                                       for k in range(min(up, down) + 1)))}


def quantize(model, mean, scale, path):
    arrays = {"mean": mean, "scale": scale}
    with torch.no_grad():
        for key, parameter in model.named_parameters():
            values = parameter.numpy()
            step_size = max(float(np.abs(values).max()) / 127, 1e-10)
            quantized = np.rint(values / step_size).clip(-127, 127).astype(np.int8)
            arrays[key] = quantized
            arrays[key + ".step"] = np.float32(step_size)
            parameter.copy_(torch.from_numpy(quantized.astype(np.float32) * step_size))
    np.savez_compressed(path, **arrays)
    return {"bytes": path.stat().st_size, "sha256": file_sha256(path)}


def scores(fit_group, cert, test, model, mean, scale):
    learning = predict(fit_group, model, mean, scale)
    certified = predict(cert, model, mean, scale)
    heldout = predict(test, model, mean, scale)
    score, correct, eligible, oracle, ties = heldout
    return {"questions": len(test.original), "exact": int(correct.sum()), "original_exact": int(test.original.sum()),
            "candidate_oracle": int(oracle.sum()), "retrieval_oracle": int(test.retrieval_hit.sum()), "ties": ties,
            "paired_vs_original": paired(correct, test.original),
            "risk": study(learning[0][learning[2]], certified[0], score, certified[1:3], (correct, eligible))}


def run(args):
    started = perf_counter()
    report, audit, groups = load(args.run)
    transfer = None
    if args.transfer is not None:
        other, other_audit, incoming = load(args.transfer)
        excluded = set(groups["cert"].identities) | set(groups["test"].identities)
        fitting = incoming["fit"]
        preserved = [idx for idx, identity in enumerate(fitting.identities) if identity not in excluded]
        transfer = {"dataset": other["dataset"], "prediction_sha256": other_audit["prediction_sha256"],
                    "excluded_fit_questions": len(fitting.identities) - len(preserved)}
        groups["fit"] = fitting.select(preserved)
    print(json.dumps({"dataset": report["dataset"], "groups": {key: len(value.original) for key, value in groups.items()}}), flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    result = {}
    for mode in args.modes:
        model, mean, scale = fit(groups["fit"], mode, args.seed, args.epochs)
        before = scores(groups["fit"], groups["cert"], groups["test"], model, mean, scale)
        receipt = quantize(model, mean, scale, args.output / f"{mode}.npz")
        after = scores(groups["fit"], groups["cert"], groups["test"], model, mean, scale)
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        total = report["neural_parameters"] + parameter_count
        if total >= 100_000_000:
            raise ValueError("the candidate generator and abstract ranker exceed the parameter budget")
        result[mode] = {"ranker_parameters": parameter_count, "total_parameters": total,
                        "int8_weights": receipt, "float32": before, "int8": after}
        print(json.dumps({"mode": mode, "float_exact": before["exact"], "int8_exact": after["exact"]}), flush=True)
    write_json(args.output / "report.json", {
        "phase": "finished", "dataset": report["dataset"], "prediction_sha256": audit["prediction_sha256"],
        "source_reader_parameters": report["neural_parameters"], "transfer": transfer, "seed": args.seed, "epochs": args.epochs,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, "gpu_bytes": 0,
        "elapsed_seconds": perf_counter() - started, "results": result,
        "provenance": capture(("evaluation/abstract_reader_study.py", "runtime/abstract_reader.py",
                               "evaluation/open_qa_evidence_calibration.py")),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--transfer", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--seed", type=int, default=457532)
    parser.add_argument("--epochs", type=int, default=16)
    args = parser.parse_args()
    if args.epochs < 1 or len(set(args.modes)) != len(args.modes):
        parser.error("use a positive epoch count and unique comparison modes")
    torch.set_num_threads(2)
    run(args)


if __name__ == "__main__":
    main()
