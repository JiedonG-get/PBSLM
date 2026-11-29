"""Fit a compact verifier on competing spans from audited calibration questions."""

import argparse
from hashlib import sha256
import gzip
import json
from pathlib import Path
import random
from time import perf_counter

from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from evaluation.open_qa_candidate_calibration import candidate_calibration_partition
from evaluation.provenance import capture
from models.file_hash import file_sha256
from runtime.open_qa import benchmark_normalizer, exact_match, normalized
from runtime.open_qa_reranker import PassageReranker
from training.train_duplex_text import write_json
from training.train_open_qa_verifier import logits


def training_pairs(run):
    report_path = run / "report.json"
    predictions_path = run / "predictions.jsonl.gz"
    report = json.loads(report_path.read_bytes())
    audit = json.loads((run / "independent-audit.json").read_bytes())
    if not all(audit.get(key) for key in ("verified", "partition_integrity", "evidence_span_integrity")):
        raise ValueError("paired verifier requires independently audited evidence")
    if audit["report_sha256"] != file_sha256(report_path) or audit["prediction_sha256"] != file_sha256(predictions_path):
        raise ValueError("candidate predictions differ from the audited source")
    normalize = benchmark_normalizer(report["dataset"])
    fitting, validation = [], []
    with gzip.open(predictions_path, "rt", encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            if row["split"] != "calibration":
                continue
            question = row["question"]
            identity = normalized(question)
            if candidate_calibration_partition(identity) != "fit":
                continue
            candidates = row["prediction"]["evidence"]
            valid = [item for item in candidates if normalize(item["answer"])]
            positive = [item for item in valid if exact_match(item["answer"], row["aliases"], normalize=normalize)]
            negative = [item for item in valid if not exact_match(item["answer"], row["aliases"], normalize=normalize)]
            partition = validation if sha256(f"verifier-v1:{identity}".encode()).digest()[0] < 51 else fitting
            if positive and negative:
                positives = [(question, item["answer"], item["text"], 1.) for item in positive[:3]]
                negatives = [(question, item["answer"], item["text"], 0.) for item in negative[:8]]
                partition.append((positives, negatives))
    if not fitting or not validation:
        raise ValueError("both fitting partitions need questions with positive and negative spans")
    return report, audit, fitting, validation


def loss(model, pairs):
    examples = [example for pair in pairs for example in pair]
    scores, targets = logits(model, examples)
    grouped = scores.reshape(-1, 2)
    ordering = F.softplus(grouped[:, 1] - grouped[:, 0]).mean()
    return F.binary_cross_entropy_with_logits(scores, targets) + ordering, grouped


@torch.inference_mode()
def evaluate(model, rows):
    model.model.eval()
    pairs = [(positives[0], negatives[0]) for positives, negatives in rows]
    total_loss = 0.
    correctly_ordered = 0
    for start in range(0, len(pairs), 16):
        batch = pairs[start:start + 16]
        value, scores = loss(model, batch)
        total_loss += float(value) * len(batch)
        correctly_ordered += int((scores[:, 0] > scores[:, 1]).sum())
    return {"questions": len(pairs), "correctly_ordered": correctly_ordered,
            "loss": total_loss / len(pairs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=700)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")
    torch.set_num_threads(2)
    torch.manual_seed(63821)
    generator = random.Random(63821)
    report, audit, fitting, validation = training_pairs(args.run)
    source = json.loads((args.source / "report.json").read_bytes())
    model_hash = file_sha256(args.source / "model.safetensors")
    if source["phase"] != "finished" or source["best_sha256"] != model_hash:
        raise ValueError("initial verifier does not match its completed training report")
    excluded = {row["sha256"] for row in report["test_exclusion_hashes"]}
    if not {source["settings"][f"{partition}_sha256"] for partition in ("training", "validation")} <= excluded:
        raise ValueError("the initial verifier's fitting sources must match the audited exclusions")
    model = PassageReranker(args.source, device="cuda")
    if model.parameters + report["neural_parameters"] >= 100_000_000:
        raise ValueError("combined reader and verifier exceed the parameter limit")
    model.model.float()
    optimizer = torch.optim.AdamW(model.model.parameters(), lr=2e-5)
    scaler = torch.amp.GradScaler("cuda")
    args.output.mkdir(parents=True, exist_ok=False)
    model.model.config.save_pretrained(args.output)
    model.tokenizer.save_pretrained(args.output)
    settings = {"prediction_fitting": "candidate-ranker-v1:fit", "prediction_sha256": audit["prediction_sha256"],
                "base_sha256": model_hash, "steps": args.steps, "seed": 63821,
                "fitting_questions": len(fitting), "internal_validation_questions": len(validation),
                "parameters": model.parameters,
                "provenance": capture(("training/train_paired_qa_verifier.py", "training/train_open_qa_verifier.py",
                                       "evaluation/open_qa_candidate_calibration.py"))}
    write_json(args.output / "run.json", settings)
    best = float("inf")
    initial = evaluate(model, validation)
    began = perf_counter()
    for step in range(1, args.steps + 1):
        pairs = [(generator.choice(positives), generator.choice(negatives))
                 for positives, negatives in generator.choices(fitting, k=16)]
        model.model.train()
        optimizer.zero_grad()
        value, _ = loss(model, pairs)
        if not torch.isfinite(value):
            raise FloatingPointError("paired verifier loss became nonfinite")
        scaler.scale(value).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.model.parameters(), 1.)
        scaler.step(optimizer)
        scaler.update()
        if step % 100 == 0 or step == args.steps:
            result = evaluate(model, validation)
            if result["loss"] < best:
                target = args.output / "model.safetensors"
                pending = target.with_suffix(".pending")
                save_file({key: tensor.detach().cpu().contiguous() for key, tensor in model.model.state_dict().items()},
                          pending, metadata={"format": "pt"})
                pending.replace(target)
                best = result["loss"]
            status = {"step": step, "initial_validation": initial, "validation": result,
                      "peak_cuda_bytes": torch.cuda.max_memory_allocated()}
            with (args.output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(status) + "\n")
            print(status, flush=True)
    write_json(args.output / "report.json", {"phase": "finished", "settings": settings,
               "seconds": perf_counter() - began, "initial_validation": initial,
               "best_sha256": file_sha256(args.output / "model.safetensors")})


if __name__ == "__main__":
    main()
