"""Measure binding and revocation with unseen keys and values."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from evaluation.coded_risk import risk_upper
from evaluation.provenance import capture
from models.episodic_key_memory import KEY_WIDTH, VALUE_WIDTH, EpisodicKeyMemory, train_loss
from models.file_hash import file_sha256
from training.train_duplex_text import write_json


EVENTS = 12
FACTS = 6
CASES = ("exact", "alias", "revised", "revoked", "unknown", "near_unknown")


def examples(rng, count):
    shape = (count, FACTS, KEY_WIDTH)
    base = rng.integers(16, size=shape, dtype=np.uint8)
    for i in range(FACTS):
        for j in range(i):
            close = np.count_nonzero(base[:, i] != base[:, j], axis=1) < 3
            while close.any():
                base[close, i] = rng.integers(16, size=(int(close.sum()), KEY_WIDTH), dtype=np.uint8)
                close = np.min(np.count_nonzero(base[:, i, None] != base[:, :i], axis=2), axis=1) < 3
    assigned = np.column_stack((np.broadcast_to(np.arange(FACTS), (count, FACTS)), rng.integers(FACTS, size=(count, EVENTS - FACTS))))
    ids = np.arange(count)
    stored = base[ids[:, None], assigned]
    values = rng.integers(16, size=(count, EVENTS, VALUE_WIDTH), dtype=np.uint8)
    cases = rng.integers(len(CASES), size=count)
    which = rng.integers(FACTS, size=count)
    changed = (cases == 2) | (cases == 3)
    chosen_revision = rng.integers(FACTS, EVENTS, size=count)
    which[changed] = assigned[ids[changed], chosen_revision[changed]]
    matched = assigned == which[:, None]
    time = np.arange(EVENTS)[None, :]
    latest = np.where(matched, time, -1).max(axis=1)
    present = rng.random((count, EVENTS)) >= .12
    present[ids, which] = True
    present[ids[changed], latest[changed]] = cases[changed] == 2
    query = base[ids, which].copy()
    alias = (cases == 1) | changed
    # Vary the spelling without changing the intended write address.
    positions = np.argsort(rng.random((count, KEY_WIDTH)), axis=1)
    query[ids[alias], positions[alias, 0]] ^= rng.integers(1, 16, size=int(alias.sum()), dtype=np.uint8)
    unknown = cases == 4
    query[unknown] = rng.integers(16, size=query[unknown].shape, dtype=np.uint8)
    near = cases == 5
    for i in (0, 1):
        query[ids[near], positions[near, i]] ^= rng.integers(1, 16, size=int(near.sum()), dtype=np.uint8)
    no_fact = unknown | near
    close = no_fact & (np.min(np.count_nonzero(query[:, None] != base, axis=2), axis=1) < 2)
    while close.any():
        query[close] = rng.integers(16, size=query[close].shape, dtype=np.uint8)
        close = no_fact & (np.min(np.count_nonzero(query[:, None] != base, axis=2), axis=1) < 2)
    target = np.where(matched & present, time, -1).max(axis=1)
    target[no_fact] = EVENTS
    return stored, query, present, target, values, cases


def pull(data, device):
    entries, queries, present, target, _, _ = data
    return tuple(torch.as_tensor(value, device=device, dtype=dtype) for value, dtype in
                 ((entries, torch.long), (queries, torch.long), (present, torch.bool), (target, torch.long)))


@torch.no_grad()
def predict(model, data, device, method):
    results = []
    stored, query, active, target, values, cases = data
    for first in range(0, len(target), 512):
        block = slice(first, first + 512)
        if method == "learned":
            logits = model(*pull(tuple(item[block] for item in data), device)[:3])
            margin, predicted = logits.topk(2, dim=-1)
            results.append((predicted[:, 0].cpu().numpy(), (margin[:, 0] - margin[:, 1]).cpu().numpy()))
        else:
            distance = np.count_nonzero(stored[block] != query[block, None], axis=2)
            enabled = active[block] & (distance <= int(method == "distance-1"))
            ordered = np.where(enabled, -distance * EVENTS + np.arange(EVENTS), -1000)
            results.append((np.where(enabled.any(axis=1), ordered.argmax(axis=1), EVENTS), np.zeros(len(distance))))
    return tuple(np.concatenate(items) for items in zip(*results, strict=True))


def summarize(data, prediction, minimum=-1.):
    selected, margins = prediction
    _, _, _, actual, values, categories = data
    selected = np.where(margins >= minimum, selected, EVENTS)
    address_known = actual < EVENTS
    answered = selected < EVENTS
    rows = np.arange(len(selected))
    # A candidate tied on all returned value symbols is still counted separately as an address error.
    safe_value = (values[rows, np.minimum(selected, EVENTS - 1)] == values[rows, np.minimum(actual, EVENTS - 1)]).all(axis=1)
    safe = answered & address_known & safe_value
    errors = int((answered & ~safe).sum())
    answers = int(answered.sum())
    grouped = {}
    for i, label in enumerate(CASES):
        match = categories == i
        grouped[label] = {"queries": int(match.sum()), "correct_values": int((match & safe).sum()),
                          "returned_wrong": int((match & answered & ~safe).sum()), "abstained": int((match & ~answered).sum())}
    return {"answered": answers, "correct": int(safe.sum()), "wrong": errors, "unknown_false_answers": int((answered & ~address_known).sum()),
            "address_errors": int((answered & (actual != selected)).sum()), "queries": len(selected),
            "upper_95": risk_upper(errors, answers, .05), "cases": grouped}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--bits", type=int, choices=(12, 18, 24, 32), default=24)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=93271)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = EpisodicKeyMemory(args.bits).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    start = perf_counter()
    for step in range(1, args.steps + 1):
        fields = pull(examples(rng, 192), args.device)
        loss = train_loss(model, *fields)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 1000 == 0 or step == args.steps:
            print(f"{step} {float(loss.detach()):.6f}", flush=True)
    checkpoint = args.output / "weights.pt"
    torch.save({"bits": args.bits, "model": model.state_dict()}, checkpoint)
    calibration = examples(np.random.default_rng(735129), 8192)
    test = examples(np.random.default_rng(471083), 16384)
    scores = predict(model, calibration, args.device, "learned")
    limits = (0., .125, .25, .5, .75, 1., 1.5, 2., 3.)
    curve = []
    for limit in limits:
        report = summarize(calibration, scores, limit)
        upper = risk_upper(report["wrong"], report["answered"], .05 / len(limits))
        curve.append({"threshold": limit, "answered": report["answered"], "errors": report["wrong"], "adjusted_upper": upper})
    passing = max((row for row in curve if row["adjusted_upper"] <= .01), key=lambda row: row["answered"], default=None)
    learned = predict(model, test, args.device, "learned")
    controls = {name: summarize(test, predict(model, test, args.device, name)) for name in ("exact", "distance-1")}
    write_json(args.output / "report.json", {"phase": "finished", "seed": args.seed, "steps": args.steps,
               "parameters": sum(p.numel() for p in model.parameters()), "weights_bytes": checkpoint.stat().st_size,
               "weights_sha256": file_sha256(checkpoint), "test_seed": 471083, "calibration_seed": 735129,
               "key_bits_per_event": args.bits, "raw_key_bits_per_event": KEY_WIDTH * 4,
               "learned": summarize(test, learned), "certified": summarize(test, learned, passing["threshold"]) if passing else None,
               "certification_choice": passing, "certification_curve": curve, "controls": controls,
               "peak_cuda_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else 0,
               "seconds": perf_counter() - start,
               "provenance": capture(("evaluation/episodic_key_study.py", "models/episodic_key_memory.py"))})


if __name__ == "__main__":
    main()
