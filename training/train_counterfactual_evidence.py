"""Train a small verifier to distinguish evidence support from answer-string presence."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import random
from shutil import disk_usage
from time import perf_counter

from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from evaluation.prepare_evidence_sets import scope
from evaluation.provenance import capture
from models.file_hash import file_sha256
from runtime.open_qa import benchmark_normalizer, exact_match, normalized
from runtime.open_qa_reranker import PassageReranker, verifier_prompt
from training.train_duplex_text import write_json


def iter_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def collect(runs, initialization):
    sources = []
    forbidden = set()
    challenge = set()
    identities = set()
    for folder in runs:
        report_file = folder / "report.json"
        source = json.loads(report_file.read_bytes())
        audit = json.loads((folder / "independent-audit.json").read_bytes())
        archive = folder / "predictions.jsonl.gz"
        if (not all(audit[key] for key in ("verified", "partition_integrity", "evidence_span_integrity"))
                or audit["report_sha256"] != file_sha256(report_file)
                or audit["prediction_sha256"] != file_sha256(archive)):
            raise ValueError("candidate archive failed independent audit verification")
        exclusions = {item["sha256"] for item in source["test_exclusion_hashes"]}
        if not {initialization[f"{name}_sha256"] for name in ("training", "validation")} <= exclusions:
            raise ValueError("initial verifier was trained outside the declared exclusions")
        sources.append((source, audit, archive))
        for row in iter_rows(archive):
            split = scope(row)
            key = normalized(row["question"])
            identities.add(key)
            if split == "validate":
                challenge.add(key)
            elif split != "learn":
                forbidden.add(key)
    train, validation = [], []
    used = set()
    for report, _, archive in sources:
        normalize = benchmark_normalizer(report["dataset"])
        for row in iter_rows(archive):
            split = scope(row)
            question = row["question"]
            key = normalized(question)
            if split not in ("learn", "validate") or key in used or key in forbidden:
                continue
            if split == "learn" and key in challenge:
                continue
            used.add(key)
            positive, negative = [], []
            for item in row["prediction"]["evidence"]:
                answer = item["answer"]
                if not normalize(answer):
                    continue
                first, last = item["offset"]
                text = item["text"]
                begin = max(first - 240, 0)
                stop = min(last + 240, len(text))
                correct = exact_match(answer, row["aliases"], normalize=normalize)
                evidence = (answer, text[begin:stop], first - begin, last - begin)
                (positive if correct else negative).append(evidence)
            if positive and negative:
                (train if split == "learn" else validation).append((question, positive[:4], negative[:12]))
    if not train or not validation:
        raise ValueError("question-disjoint positive and negative evidence is required")
    return sources, train, validation, identities


def read_auxiliary(path, identities):
    """Keep supplemental supervision away from every benchmark question."""
    groups = []
    used = set()
    excluded = 0
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for sample in map(json.loads, stream):
            question = sample["question"]
            key = normalized(question)
            if key in identities:
                excluded += 1
                continue
            if key in used or not sample["positive"] or not sample["negative"]:
                continue
            for answer, passage, first, last in [*sample["positive"], *sample["negative"]]:
                if not (0 <= first < last <= len(passage) and passage[first:last] == answer):
                    raise ValueError("supplemental training span does not reconstruct from its passage")
            groups.append((question, sample["positive"], sample["negative"]))
            used.add(key)
    if not groups:
        raise ValueError("supplemental examples contain no disjoint training questions")
    return groups, excluded


def make_batch(groups, rng, *, validation=False):
    choices = [(question, positives[0] if validation else rng.choice(positives),
                negatives[0] if validation else rng.choice(negatives)) for question, positives, negatives in groups]
    records = []
    for i, (question, positive, negative) in enumerate(choices):
        answer, text, _, _ = positive
        foil, other, begin, end = negative
        other_question, next_positive, _ = choices[(i + 1) % len(choices)]
        injected = other[:begin] + answer + other[end:]
        # Reusing the answer surface while replacing either the question or passage tests spurious support.
        alternatives = ((question, foil, other), (other_question, answer, text), (question, answer, injected))
        records.append(((question, answer, text), *alternatives))
    return records


def forward(pipeline, rows):
    examples = [example for row in rows for example in row]
    tokens = pipeline.tokenizer([verifier_prompt(q, a) for q, a, _ in examples], [text for _, _, text in examples],
                               padding=True, truncation=True, max_length=160, return_tensors="pt")
    with torch.autocast("cuda", dtype=torch.float16):
        result = pipeline.model(**{key: tensor.to(pipeline.device) for key, tensor in tokens.items()})
    return result.logits.float().reshape(len(rows), -1)


@torch.inference_mode()
def validate(pipeline, data):
    pipeline.model.eval()
    report = Counter()
    loss = 0.
    examples = make_batch(data, None, validation=True)
    for begin in range(0, len(data), 16):
        rows = examples[begin:begin + 16]
        score = forward(pipeline, rows)
        loss += float((score.logsumexp(dim=1) - score[:, 0]).sum())
        report.update(all_three=int((score[:, :1] > score[:, 1:]).all(dim=1).sum()),
                      wrong_span=int((score[:, 0] > score[:, 1]).sum()),
                      swapped_question=int((score[:, 0] > score[:, 2]).sum()),
                      injected_answer=int((score[:, 0] > score[:, 3]).sum()))
    return {"questions": len(data), "loss": loss / len(data), **report}


def save_best(pipeline, path):
    pending = path.with_suffix(".pending")
    save_file({key: tensor.detach().cpu().contiguous() for key, tensor in pipeline.model.state_dict().items()},
              pending, metadata={"format": "pt"})
    pending.replace(path)


def train(args):
    torch.set_num_threads(2)
    torch.manual_seed(72914)
    rng = random.Random(72914)
    receipt = json.loads((args.source / "report.json").read_bytes())
    weights = file_sha256(args.source / "model.safetensors")
    if receipt["phase"] != "finished" or receipt["best_sha256"] != weights:
        raise ValueError("verifier initialization does not match its completed receipt")
    sources, training, validation, identities = collect(args.runs, receipt["settings"])
    auxiliary, excluded = [], 0
    if args.auxiliary:
        prepared = json.loads(args.auxiliary.with_name("report.json").read_bytes())
        if (prepared["phase"] != "finished"
                or prepared["examples_sha256"] != file_sha256(args.auxiliary)
                or prepared["exclusion_sha256"] != [audit["prediction_sha256"] for _, audit, _ in sources]):
            raise ValueError("supplemental data has an incompatible evidence receipt")
        auxiliary, excluded = read_auxiliary(args.auxiliary, identities)
    model = PassageReranker(args.source, device="cuda")
    model.model.float()
    if max(source["neural_parameters"] for source, _, _ in sources) + model.parameters >= 100_000_000:
        raise ValueError("reader and verifier exceed the parameter limit")
    args.output.mkdir(parents=True, exist_ok=True)
    if disk_usage(args.output).free < 10 * (1 << 30):
        raise RuntimeError("insufficient space for verifier checkpoint")
    model.model.config.save_pretrained(args.output)
    model.tokenizer.save_pretrained(args.output)
    optimizer = torch.optim.AdamW(model.model.parameters(), lr=2e-5, weight_decay=.02)
    scaler = torch.amp.GradScaler("cuda")
    config = {"base_sha256": weights, "parameters": model.parameters, "seed": 72914,
              "training_questions": len(training), "validation_questions": len(validation),
              "training_sha256": receipt["settings"]["training_sha256"],
              "validation_sha256": receipt["settings"]["validation_sha256"],
              "fit_prediction_sha256": [audit["prediction_sha256"] for _, audit, _ in sources]}
    if auxiliary:
        config["auxiliary"] = {"sha256": file_sha256(args.auxiliary), "training_questions": len(auxiliary),
                               "excluded_benchmark_questions": excluded, "examples_per_batch": 6,
                               "preparation_report_sha256": file_sha256(args.auxiliary.with_name("report.json"))}
    run = args.output / "run.json"
    checkpoint = args.output / "latest.pt"
    target = args.output / "model.safetensors"
    if run.exists() and json.loads(run.read_bytes())["settings"] != config:
        raise ValueError("resume sources differ from the saved run")
    write_json(run, {"settings": config, "provenance": capture(("training/train_counterfactual_evidence.py",
                                                               "evaluation/prepare_evidence_sets.py"))})
    step, elapsed, best = 0, 0., float("inf")
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        rng.setstate(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        step, elapsed, best = state["step"], state["effective_seconds"], state["best_loss"]
    else:
        initial = validate(model, validation)
        write_json(args.output / "initial.json", initial)
        best = initial["loss"]
        save_best(model, target)
    started = perf_counter()
    while True:
        step += 1
        groups = rng.choices(training, k=6 if auxiliary else 12)
        if auxiliary:
            groups += rng.choices(auxiliary, k=6)
            rng.shuffle(groups)
        rows = make_batch(groups, rng)
        model.model.train()
        optimizer.zero_grad(set_to_none=True)
        scores = forward(model, rows)
        labels = torch.zeros_like(scores)
        labels[:, 0] = 1.
        # Injection may accidentally state the correct fact, so treat this as weak negative supervision.
        weights = scores.new_tensor((1., 1., .5, .25))
        pointwise = F.binary_cross_entropy_with_logits(scores, labels, weight=weights)
        pairwise = (F.softplus(scores[:, 1:] - scores[:, :1]) * weights[1:]).mean()
        loss = pointwise + pairwise
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite verifier loss")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.model.parameters(), 1.)
        scaler.step(optimizer)
        scaler.update()
        seconds = elapsed + perf_counter() - started
        finished = seconds >= args.seconds or (args.steps and step >= args.steps)
        if step == 1 or step % args.checkpoint_every == 0 or finished:
            measurement = validate(model, validation)
            if measurement["loss"] < best:
                best = measurement["loss"]
                save_best(model, target)
            row = {"step": step, "effective_seconds": seconds, "validation": measurement,
                   "best_validation_loss": best, "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
                   "disk_free_bytes": disk_usage(args.output).free}
            pending = checkpoint.with_suffix(".pending")
            torch.save({"model": model.model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                        "rng": rng.getstate(), "cuda_rng": torch.cuda.get_rng_state(), "step": step,
                        "effective_seconds": seconds, "best_loss": best}, pending)
            pending.replace(checkpoint)
            with (args.output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")
            write_json(args.output / "status.json", row)
            print(json.dumps(row), flush=True)
            if row["disk_free_bytes"] < 10 * (1 << 30):
                raise RuntimeError("verifier reached the disk reserve")
        if finished:
            break
    write_json(args.output / "report.json", {"phase": "finished", "settings": config, "best_sha256": file_sha256(target),
              "latest_sha256": file_sha256(checkpoint), "training": row,
              "initial_sha256": file_sha256(args.output / "initial.json")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--auxiliary", type=Path)
    parser.add_argument("--seconds", type=int, default=3600)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    args = parser.parse_args()
    if args.seconds < 1 or args.steps < 0 or args.checkpoint_every < 1:
        parser.error("time and checkpoint budgets must be positive")
    train(args)


if __name__ == "__main__":
    main()
