"""Train source-aware answer ranking and measure selective risk on a separate calibration fold."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from evaluation.open_qa_evidence_calibration import fit, study
from evaluation.prepare_evidence_sets import EXTENDED_FEATURES, FEATURES, PARTITIONS
from evaluation.provenance import capture
from models.evidence_set_ranker import EvidenceSetRanker, answer_labels, contrastive_loss
from models.file_hash import file_sha256
from training.train_duplex_text import write_json


MODES = ("span", "span-extended", "source-base", "source", "neural", "counterfactual", "witness", "witness-balance")


def load(folder, device):
    receipt = json.loads((folder / "report.json").read_bytes())
    path = folder / "arrays.npz"
    if file_sha256(path) != receipt["arrays_sha256"]:
        raise ValueError("evidence arrays differ from preparation receipt")
    with np.load(path) as arrays:
        partitions = arrays["partitions"]
        names = ("features", "targets", "answers", "sources", "baseline", "retrieved")
        folds = {name: tuple(torch.from_numpy(arrays[key][partitions == index]).to(device) for key in names)
                 for index, name in enumerate(PARTITIONS)}
    if {key: len(value[0]) for key, value in folds.items()} != receipt["splits"]:
        raise ValueError("question counts differ from preparation receipt")
    return receipt, folds


def batch(model, rows, width, drop_source=False):
    features, exact, answers, sources, _, _ = rows
    valid = answers >= 0
    if drop_source:
        removed = torch.randint(answers.shape[1], (len(answers), 1), device=answers.device)
        removed = sources.gather(1, removed)
        valid = valid & (sources != removed)
    labels = answer_labels(answers.long(), exact, valid)
    scores, null, support = model(features[:, :, :width], answers.long(), sources.long(), valid)
    return scores, null, support, labels


@torch.inference_mode()
def collect(model, rows, width, *, stability_gate=False):
    result = []
    for start in range(0, len(rows[0]), 256):
        group = tuple(value[start:start + 256] for value in rows)
        scores, null, support, labels = batch(model, group, width)
        ordered = scores.argsort(dim=1, descending=True, stable=True)
        picked = ordered[:, :2]
        top = scores.gather(1, picked)
        valid = support.gather(1, picked[:, :1]).squeeze(1) > 0
        correct = labels.gather(1, picked[:, :1]).squeeze(1) & valid
        chosen_support = support.gather(1, picked[:, :1]).flatten()
        alternative = support.gather(1, picked[:, 1:]).flatten() > 0
        margin = torch.where(alternative, top[:, 0] - top[:, 1], torch.zeros_like(null))
        scores_for_gate = torch.stack(((top[:, 0] - null).clamp(-30., 30.), margin.clamp(-30., 30.),
                                       chosen_support.float().log1p(), (support > 0).sum(dim=1).float().log1p()), dim=-1)
        if stability_gate:
            dropped, dropped_null, remaining, matches = remove_top_source(model, group, width, picked[:, :1])
            chosen = picked[:, :1]
            remains = (remaining.gather(1, chosen).flatten() > 0) & matches.any(dim=1)
            adjusted = dropped.gather(1, chosen).flatten()
            alternative = dropped.scatter(1, chosen, -10000.).max(dim=1).values
            extra = torch.stack((remains.float(), (dropped.argmax(dim=1) == chosen.flatten()).float() * remains,
                                 torch.where(remains, (adjusted - dropped_null).clamp(-30., 30.), 0.),
                                 torch.where(remains, (adjusted - alternative).clamp(-30., 30.), 0.)), dim=1)
            scores_for_gate = torch.cat((scores_for_gate, extra), dim=1)
        ranked_gold = labels.gather(1, ordered)
        first_gold = ranked_gold.to(torch.int64).argmax(dim=1) + 1
        first_gold = torch.where(labels.any(dim=1), first_gold, 0)
        result.append((scores_for_gate, correct, valid, labels.any(dim=1), picked[:, 0], chosen_support, first_gold))
    return tuple(torch.cat(items).cpu().numpy() for items in zip(*result, strict=True))


@torch.inference_mode()
def remove_top_source(model, rows, width, chosen):
    features, _, answers, sources, _, _ = rows
    supporting = (answers == chosen) & (answers >= 0)
    best = features[:, :, 0].masked_fill(~supporting, -10000.).argmax(dim=1)
    removed = sources.gather(1, best[:, None])
    visible = (answers >= 0) & (sources != removed)
    scores, null, count = model(features[:, :, :width], answers.long(), sources.long(), visible)
    return scores, null, count, visible


@torch.inference_mode()
def source_sensitivity(model, rows, width, picks):
    counters = Counter()
    for start in range(0, len(rows[0]), 128):
        part = slice(start, start + 128)
        group = tuple(column[part] for column in rows)
        _, exact, answers, _, _, _ = group
        chosen = torch.as_tensor(picks[part], device=answers.device)[:, None]
        supporting = (answers == chosen) & (answers >= 0)
        # Test the highest original reader margin within the chosen answer.
        result, _, n, visible = remove_top_source(model, group, width, chosen)
        picked = result.argmax(dim=1)[:, None]
        eligible = supporting.any(dim=1)
        survives = (n.gather(1, chosen).flatten() > 0) & eligible
        switched = (picked != chosen).flatten()
        remaining_gold = (exact & visible).any(dim=1)
        counters.update(answers=int(eligible.sum()), removed_last_support=int((eligible & ~survives).sum()),
                        switched_despite_remaining_support=int((switched & survives).sum()),
                        removed_all_gold=int(((exact & (answers >= 0)).any(dim=1) & ~remaining_gold).sum()))
    return dict(counters)


def train(args):
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    receipt, data = load(args.data, args.device)
    transfer = None
    if args.evaluation_data is not None:
        alternative, target = load(args.evaluation_data, args.device)
        compatible = ("dataset", "feature_names", "reader_parameters", "verifier_sha256")
        if any(alternative[key] != receipt[key] for key in compatible):
            raise ValueError("transfer requires the same dataset and compatible verifier inputs")
        if target["test"][0].shape[0] != data["test"][0].shape[0]:
            raise ValueError("transfer must use the same held-out question count")
        if alternative["question_partitions"] != receipt["question_partitions"]:
            raise ValueError("transfer must use the same question splits")
        data.update({name: target[name] for name in ("gate", "cert", "test")})
        transfer = {"target_predictions_sha256": alternative["source_prediction_sha256"],
                    "target_feature_receipt_sha256": file_sha256(args.evaluation_data / "report.json"),
                    "protocol": "transfer ranking, recalibrate confidence on the destination evidence"}
    widths = {
        "span": len(FEATURES), "span-extended": len(EXTENDED_FEATURES) - 3, "source-base": len(FEATURES),
        "source": len(EXTENDED_FEATURES) - 3, "neural": len(EXTENDED_FEATURES) - 2,
        "counterfactual": len(EXTENDED_FEATURES), "witness": len(receipt["feature_names"]),
        "witness-balance": len(receipt["feature_names"]),
    }
    width = widths[args.mode]
    uses_verifier = args.mode in ("neural", "counterfactual", "witness", "witness-balance")
    if uses_verifier and not receipt["verifier_parameters"]:
        raise ValueError("requested mode needs neural verifier scores")
    if args.mode in ("witness", "witness-balance") and not receipt.get("witness_features"):
        raise ValueError("requested mode needs additional witness evidence")
    witness_start = None
    if args.amplify:
        if args.mode not in ("witness", "witness-balance"):
            raise ValueError("amplification requires witness features in the selected mode")
        witness_start = receipt["feature_names"].index("witnesses_examined")
    model = EvidenceSetRanker(width, grouped=args.mode not in ("span", "span-extended"),
                              source_context=args.mode == "witness-balance", witness_start=witness_start).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.015)
    generator = torch.Generator().manual_seed(args.seed)
    learn = data["learn"]
    began = perf_counter()
    validation_score = (-1, float("-inf"))
    best = None
    for epoch in range(args.epochs):
        for ids in torch.randperm(len(learn[0]), generator=generator).split(128):
            rows = tuple(values[ids] for values in learn)
            output = batch(model, rows, width)
            loss = contrastive_loss(*output, args.objective)
            if args.dropout:
                loss = loss + .35 * contrastive_loss(*batch(model, rows, width, True), args.objective)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        v, correct, eligible, *_ = collect(model, data["validate"], width)
        score = (int(correct.sum()), -float(np.logaddexp(0., (1 - 2 * correct.astype(float)) * v[:, 0])[eligible].mean()))
        if score > validation_score:
            validation_score = score
            best = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    model.load_state_dict(best)
    gate, cert, test = (collect(model, data[name], width, stability_gate=args.stability_gate) for name in ("gate", "cert", "test"))
    mean, scale, weights = fit(gate[0][gate[2]], gate[1][gate[2]])

    def confidence(rows):
        return weights[0] + ((rows[0] - mean) / scale) @ weights[1:]

    risk = study(confidence(gate)[gate[2]], confidence(cert), confidence(test), cert[1:3], test[1:3])
    _, correct, eligible, oracle, picks, support, first_gold = test
    _, _, answers, sources, baseline, retrieved = (value.cpu().numpy() for value in data["test"])
    retries = [len(set(zip(a[a >= 0], s[a >= 0], strict=True))) < int((a >= 0).sum())
               for a, s in zip(answers, sources, strict=True)]
    params = sum(value.numel() for value in model.parameters())
    total_params = params + receipt["reader_parameters"] + (receipt["verifier_parameters"] if uses_verifier else 0)
    if total_params >= 100_000_000:
        raise ValueError("evidence ranker exceeds the parameter budget")
    args.output.mkdir(parents=True, exist_ok=False)
    weights_file = args.output / "model.pt"
    torch.save({"model": best, "width": width, "grouped": model.grouped, "source_context": model.source_context,
                "stability_gate": args.stability_gate, "witness_start": witness_start,
                "gate": [x.tolist() for x in (mean, scale, weights)],
                "feature_names": receipt["feature_names"][:width]}, weights_file)
    correctness_file = args.output / "heldout-correctness.npz"
    np.savez_compressed(correctness_file, correct=correct, baseline=baseline, first_gold=first_gold)
    write_json(args.output / "report.json", {
        "phase": "finished", "dataset": receipt["dataset"], "mode": args.mode, "source_drop_training": args.dropout,
        "source_stability_gate": args.stability_gate,
        "objective": args.objective, "amplify_witness": args.amplify,
        "source_prediction_sha256": receipt["source_prediction_sha256"], "feature_receipt_sha256": file_sha256(args.data / "report.json"),
        "splits": receipt["splits"], "validation_exact": validation_score[0], "seed": args.seed, "epochs": args.epochs,
        "transfer": transfer,
        "parameters": params, "total_parameters": total_params, "model_sha256": file_sha256(weights_file),
        "heldout_correctness_sha256": file_sha256(correctness_file),
        "peak_ranker_cuda_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else 0,
        "elapsed_seconds": perf_counter() - began, "risk": risk,
        "test": {"questions": len(correct), "correct": int(correct.sum()), "with_candidates": int(eligible.sum()),
                 "oracle": int(oracle.sum()), "selection_errors": int((oracle & ~correct).sum()),
                 "candidate_missing_despite_retrieval": int((retrieved & ~oracle).sum()),
                 "candidate_missing_without_retrieval": int((~retrieved & ~oracle).sum()),
                 "baseline_correct": int(baseline.sum()), "gains": int((correct & ~baseline).sum()),
                 "losses": int((baseline & ~correct).sum()), "has_duplicate_answer_source": sum(retries),
                 "selected_with_multiple_supports": int((support > 1).sum()),
                 "correct_in_top_three": int(((first_gold > 0) & (first_gold <= 3)).sum()),
                 "mean_reciprocal_rank": float((np.divide(1., first_gold, out=np.zeros_like(first_gold, dtype=float),
                                                        where=first_gold > 0)).mean())},
        "source_sensitivity": source_sensitivity(model, data["test"], width, picks),
        "provenance": capture(("evaluation/evidence_set_study.py", "models/evidence_set_ranker.py")),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evaluation-data", type=Path)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--seed", type=int, default=614971)
    parser.add_argument("--dropout", action="store_true")
    parser.add_argument("--stability-gate", action="store_true")
    parser.add_argument("--objective", choices=("baseline", "strengthen", "separate", "combined"), default="baseline")
    parser.add_argument("--amplify", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    train(args)


if __name__ == "__main__":
    main()
