"""Timed, paired training and closed-book evaluation for dense PBSLM growth."""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
from itertools import groupby
import json
import math
from pathlib import Path
import random
from shutil import disk_usage
from time import monotonic

import torch
from torch.nn import functional as F

from evaluation.duplex_growth_data import build_facts, evaluation_examples, training_examples
from evaluation.provenance import capture
from models.duplex_growth import widen_feed_forward
from models.duplex_lm import file_sha256, load_checkpoint, save_checkpoint
from runtime.duplex_tokens import DuplexTokenizer, END, PAD, START, SPECIAL
from training.train_duplex_text import TextBatches, loss as language_loss, write_json


def encode_examples(tokenizer, items, window):
    output = []
    for prefix, answer in items:
        prompt = [START, *tokenizer.encode(prefix)]
        tail = [*tokenizer.encode(answer), END]
        if len(prompt) + len(tail) - 1 > window:
            raise ValueError("a fact example exceeds the model window")
        output.append((prompt + tail[:-1], [-100] * (len(prompt) - 1) + tail))
    return output


def fact_batch(rows, device):
    length = max(len(ids) for ids, _ in rows)
    inputs = [ids + [PAD] * (length - len(ids)) for ids, _ in rows]
    targets = [labels + [-100] * (length - len(labels)) for _, labels in rows]
    return torch.tensor(inputs, device=device), torch.tensor(targets, device=device)


def select_batch(new, old, corpus, *, seed, batch, length):
    rng = random.Random(seed)
    texts = torch.Generator().manual_seed(seed)
    facts = rng.choices(new, k=batch // 2) + rng.choices(old, k=batch // 2)
    language = "en" if rng.random() < .5 else "zh"
    text = corpus.draws(language, "train", length=length, count=batch, generator=texts)
    return facts, text


def train_step(model, optimizer, scaler, batch, device, *, extra_loss=None):
    facts, text = batch
    x, y = fact_batch(facts, device)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        hidden, _ = model.encode(x)
        factual = F.cross_entropy(model.logits(hidden).flatten(0, 1), y.flatten())
        prose = language_loss(model, text, device.type, mixed=False)
        objective = .65 * factual + .35 * prose
        if extra_loss is not None:
            objective = objective + extra_loss(model)
    if not torch.isfinite(objective).item():
        raise RuntimeError("training loss became nonfinite")
    scaler.scale(objective).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    scaler.step(optimizer)
    scaler.update()
    return float(factual.detach()), float(prose.detach())


@torch.inference_mode()
def predict(model, tokenizer, prompts, device, steps=7, *, stop_at_end=False):
    indexed = [(i, [START, *tokenizer.encode(prompt)]) for i, prompt in enumerate(prompts)]
    answers = [""] * len(indexed)
    lengths = sorted(indexed, key=lambda item: len(item[1]))
    for _, same_length in groupby(lengths, key=lambda item: len(item[1])):
        rows = list(same_length)
        ids = torch.tensor([tokens for _, tokens in rows], device=device)
        hidden, state = model.encode(ids, keep_state=True)
        predicted = []
        finished = torch.zeros(len(rows), dtype=torch.bool, device=device) if stop_at_end else None
        for _ in range(steps):
            logits = model.logits(hidden[:, -1]).float()
            end_score = logits[:, END].clone() if stop_at_end else None
            logits[:, :len(SPECIAL)] = -torch.inf
            if stop_at_end:
                logits[:, END] = end_score
            next_token = logits.argmax(dim=-1)
            if stop_at_end:
                next_token = next_token.masked_fill(finished, END)
                finished = finished | (next_token == END)
            predicted.append(next_token)
            hidden, state = model.encode(predicted[-1][:, None], state=state, keep_state=True)
        tokens = torch.stack(predicted, dim=1).cpu().tolist()
        for (index, _), answer in zip(rows, tokens, strict=True):
            answers[index] = tokenizer.decode(answer)
    return answers


@torch.inference_mode()
def evaluate(model, tokenizer, corpus, cases, device, *, full=False):
    model.eval()
    groups = {}
    for row in cases:
        groups.setdefault(row[0], []).append(row)
    chosen = [row for group in groups.values() for row in (group if full else group[:12])]
    guesses = predict(model, tokenizer, [row[1] for row in chosen], device)
    scores = {group: {"count": 0, "correct": 0, "stale": 0} for group in groups}
    examples = []
    for (group, prompt, correct, prior), guess in zip(chosen, guesses, strict=True):
        result = guess.lstrip().split(".", 1)[0].strip().casefold()
        scores[group]["count"] += 1
        scores[group]["correct"] += int(result == correct.casefold())
        scores[group]["stale"] += int(prior is not None and result == prior.casefold())
        if full or len(examples) < 12:
            examples.append({"group": group, "prompt": prompt, "expected": correct, "output": guess})
    rng = torch.Generator().manual_seed(215303)
    prose = {}
    for language in ("en", "zh"):
        losses = [float(language_loss(model, corpus.draws(language, "validation", count=8, length=96,
                                                         generator=rng), device.type, mixed=False))
                  for _ in range(5 if full else 2)]
        prose[language] = sum(losses) / len(losses)
    free_prompts = ["At the public library, she opened the old notebook.", "清晨，她翻开桌上的笔记本。"]
    free = predict(model, tokenizer, free_prompts, device, steps=24)
    model.train()
    return {"facts": scores, "prose_token_loss": prose, "free_text": list(zip(free_prompts, free, strict=True)),
            "examples": examples}


def count(model):
    return sum(parameter.numel() for parameter in model.parameters())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "corpus", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=21600)
    parser.add_argument("--interval", type=float, default=600)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=671093)
    parser.add_argument("--extra", type=int, default=256)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or min(args.seconds, args.interval, args.extra, args.batch) <= 0:
        parser.error("time, reporting interval, width increment and batch must be positive")
    if args.batch < 2 or args.batch % 2:
        parser.error("use a positive even batch size")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    corpus = TextBatches(args.corpus)
    tokenizer = DuplexTokenizer.load(corpus.tokenizer_path)
    base, checkpoint = load_checkpoint(args.base, corpus.tokenizer_path)
    del checkpoint
    device = torch.device(args.device)
    models = {"same_width": base, "grown": deepcopy(base)}
    for model in models.values():
        model.to(device)
    facts = build_facts(args.seed)
    write_json(args.output / "facts.json", facts)
    source = capture(("evaluation/duplex_weight_research.py", "evaluation/duplex_growth_data.py",
                      "models/duplex_lm.py", "models/duplex_growth.py"))
    manifest = {"base_sha256": file_sha256(args.base), "corpus_manifest_sha256": corpus.digest,
                "seed": args.seed, "seconds": args.seconds, "extra_per_phase": args.extra,
                "facts_sha256": file_sha256(args.output / "facts.json"), "device": str(device), "provenance": source}
    write_json(args.output / "manifest.json", manifest)
    initial = evaluate(base, tokenizer, corpus, evaluation_examples(facts, 0), device, full=True)
    write_json(args.output / "initial.json", initial)
    started_utc = datetime.now(timezone.utc).isoformat()
    start = monotonic()
    phases, history, total_steps = [], [], 0
    recent = {}

    def publish(phase, stage_steps, *, complete=False):
        elapsed = monotonic() - start
        write_json(args.output / "progress.json", {"phase": "complete" if complete else "running",
                   "started_utc": started_utc, "updated_utc": datetime.now(timezone.utc).isoformat(),
                   "elapsed_seconds": elapsed, "minimum_seconds": args.seconds, "stage": phase,
                   "stage_steps_per_arm": stage_steps, "steps_per_arm": total_steps, "recent_loss": recent,
                   "phases_completed": len(phases),
                   "parameters": {arm: count(model) for arm, model in models.items()},
                   "available_disk_bytes": disk_usage(args.output).free})

    publish(0, 0)
    for phase, fraction in enumerate((.16, .33, .50, .71, 1.)):
        if phase < 4:
            widen_feed_forward(models["grown"], args.extra)
        examples = [encode_examples(tokenizer, split, base.config.window) for split in training_examples(facts, phase)]
        cases = evaluation_examples(facts, phase)
        optimizers = {arm: torch.optim.AdamW(model.parameters(), lr=9e-5, fused=device.type == "cuda")
                      for arm, model in models.items()}
        scalers = {arm: torch.amp.GradScaler(device.type, enabled=device.type == "cuda") for arm in models}
        deadline = start + args.seconds * fraction
        last_eval = last_report = monotonic()
        stage_steps = 0
        metrics = {}
        while True:
            data = select_batch(*examples, corpus, seed=args.seed + total_steps, batch=args.batch, length=96)
            for arm, model in models.items():
                factual, prose = train_step(model, optimizers[arm], scalers[arm], data, device)
                recent[arm] = {"factual": factual, "prose": prose}
            total_steps += 1
            stage_steps += 1
            now = monotonic()
            finished = now >= deadline
            if now - last_report >= 30:
                if disk_usage(args.output).free < 3 << 30:
                    raise RuntimeError("disk space fell below the training reserve")
                publish(phase, stage_steps)
                last_report = now
            if finished or now - last_eval >= args.interval:
                metrics = {arm: evaluate(model, tokenizer, corpus, cases, device, full=finished)
                           for arm, model in models.items()}
                history.append({"stage": phase, "steps_per_arm": total_steps, "elapsed_seconds": monotonic() - start,
                                "results": metrics})
                write_json(args.output / "evaluations.json", history)
                last_eval = monotonic()
            if finished:
                break
        phases.append({"stage": phase, "steps_per_arm": stage_steps, "results": metrics,
                       "parameters": {arm: count(model) for arm, model in models.items()}})
        if disk_usage(args.output).free < 3 << 30:
            raise RuntimeError("disk space fell below the checkpoint reserve")
        for arm, model in models.items():
            save_checkpoint(args.output / f"{arm}.pt", model, tokenizer_sha256=file_sha256(corpus.tokenizer_path),
                            stage="dense_factual_growth", progress={"steps": total_steps, "phase": phase},
                            optimizer=optimizers[arm], rng=torch.Generator().manual_seed(args.seed + total_steps),
                            settings={"manifest": file_sha256(args.output / "manifest.json")})
        publish(phase, stage_steps)
    write_json(args.output / "report.json", {"phase": "complete", "elapsed_seconds": monotonic() - start,
               "started_utc": started_utc, "initial": initial, "phases": phases, "manifest": manifest,
               "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
               "artifact_sha256": {arm: file_sha256(args.output / f"{arm}.pt") for arm in models}})
    publish(phase, stage_steps, complete=True)


if __name__ == "__main__":
    main()
