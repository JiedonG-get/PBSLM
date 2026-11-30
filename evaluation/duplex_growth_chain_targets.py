"""Test whether generating a relation path improves held-out closed-book composition."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import random
import re
from time import monotonic

import torch

from evaluation.audit_duplex_growth_composition import first_sentence
from evaluation.duplex_growth_data import PREFIXES, SUFFIXES, station_examples
from evaluation.duplex_weight_research import encode_examples, predict, select_batch, train_step
from evaluation.provenance import capture
from models.duplex_lm import file_sha256, load_checkpoint
from runtime.duplex_tokens import DuplexTokenizer
from training.train_duplex_text import TextBatches, write_json


def district_prompt(station):
    return f"Which district serves {station} Station?\nAnswer:"


def training_prompts(station, diverse):
    prompts = [district_prompt(station)]
    if diverse:
        prompts.extend((
            f"Identify the district containing {station} Station.\nAnswer:",
            f"{station} Station lies in which district?\nAnswer:",
            f"What district does {station} Station belong to?\nAnswer:",
        ))
    return prompts


def paths(facts, phase):
    rows = [(index, row) for index, row in enumerate(facts["stations"]) if row["batch"] <= phase]
    districts = facts["districts"]
    replay, taught, holdout = [], [], []
    for index, row in rows:
        station, city = row["station"], row["city"]
        district = districts[city]
        replay.extend(station_examples(row, city, district, teach_composition=False))
        entry = (station, city, district)
        (taught if index % 4 == 0 else holdout).append(entry)
    truth = {row["station"] for row in facts["stations"]}
    withheld_unknown = set(facts["unknown"])
    candidates = sorted({f"{first} {second}" for first in PREFIXES for second in SUFFIXES}
                        - truth - withheld_unknown)
    train_unknown = random.Random(facts["seed"]).sample(candidates, 16)
    replay.extend((f"Which district includes {city}?\nAnswer:", f" {district}.")
                  for city, district in districts.items())
    replay.extend((district_prompt(station), " Unknown.") for station in train_unknown)
    return replay, taught, holdout, train_unknown


def target_rows(taught, emit_path, diverse):
    output = []
    for station, city, district in taught:
        target = f" {city}, which is in {district}." if emit_path else f" {district}."
        output.extend((prompt, target) for prompt in training_prompts(station, diverse))
    return output


@torch.inference_mode()
def evaluate(model, tokenizer, holdout, unknown, device, *, diverse=False, semantic_paraphrases=False):
    model.eval()
    groups = {
        "training_question_form": [(district_prompt(station), city, district)
                                   for station, city, district in holdout],
        "unseen_question_form": [(f"To file a report for {station} Station, send it to", city, district)
                                 for station, city, district in holdout],
        "unknown_station": [(district_prompt(station), None, None) for station in unknown],
    }
    if diverse:
        groups["heldout_explicit_form"] = [(f"Name the district in charge of {station} Station.\nAnswer:", city, district)
                                          for station, city, district in holdout]
    if semantic_paraphrases:
        groups["heldout_administrative_area"] = [
            (f"Which local administrative area contains {station} Station?\nAnswer:", city, district)
            for station, city, district in holdout
        ]
        groups["heldout_jurisdiction"] = [
            (f"Name the administrative jurisdiction that covers {station} Station.\nAnswer:", city, district)
            for station, city, district in holdout
        ]
    output = {}
    for name, cases in groups.items():
        generations = predict(model, tokenizer, [row[0] for row in cases], device, steps=16)
        rows = []
        for (prompt, city, district), generated in zip(cases, generations, strict=True):
            first = first_sentence(generated)
            parts = re.fullmatch(r"(.+), which is in (.+)", first)
            emitted_city, answer = parts.groups() if parts else (None, first)
            refusal = first == "unknown"
            correct = refusal if district is None else answer == district.casefold()
            correct_path = (city is not None and emitted_city == city.casefold() and correct)
            rows.append({"prompt": prompt, "city": city, "district": district, "generated": generated,
                         "correct": correct, "correct_complete_path": correct_path, "refused": refusal})
        output[name] = {
            "count": len(rows), "correct": sum(row["correct"] for row in rows),
            "correct_complete_paths": sum(row["correct_complete_path"] for row in rows),
            "refused": sum(row["refused"] for row in rows), "examples": rows,
        }
    model.train()
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "corpus", "facts", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--interval", type=int, default=500)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=683227)
    parser.add_argument("--diverse-prompts", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.interval, args.batch) < 1 or args.batch % 2:
        parser.error("steps, interval and even batch size must be positive")

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    corpus = TextBatches(args.corpus)
    tokenizer = DuplexTokenizer.load(corpus.tokenizer_path)
    base, checkpoint = load_checkpoint(args.base, corpus.tokenizer_path)
    phase = checkpoint["progress"]["phase"]
    if not 0 <= phase < 4:
        parser.error("use a pre-correction stage checkpoint")
    del checkpoint
    facts = json.loads(args.facts.read_text(encoding="utf-8"))
    replay, taught, holdout, training_unknown = paths(facts, phase)
    unknown = facts["unknown"]
    if args.diverse_prompts:
        replay.extend((prompt, " Unknown.") for station in training_unknown
                      for prompt in training_prompts(station, diverse=True)[1:])
    selected = {"answer_only": target_rows(taught, False, args.diverse_prompts),
                "generate_path": target_rows(taught, True, args.diverse_prompts)}
    encoded_replay = encode_examples(tokenizer, replay, base.config.window)
    encoded = {name: encode_examples(tokenizer, rows, base.config.window) for name, rows in selected.items()}
    write_json(args.output / "data.json", {"replay": replay, "path_targets": selected,
                                           "holdout": holdout, "training_unknown": training_unknown,
                                           "holdout_unknown": unknown})
    device = torch.device(args.device)
    initial = evaluate(base.to(device), tokenizer, holdout, unknown, device, diverse=args.diverse_prompts)
    models = {"answer_only": base, "generate_path": deepcopy(base)}
    optimizers = {name: torch.optim.AdamW(model.parameters(), lr=9e-5, fused=device.type == "cuda")
                  for name, model in models.items()}
    scalers = {name: torch.amp.GradScaler(device.type, enabled=device.type == "cuda") for name in models}
    manifest = {
        "base_sha256": file_sha256(args.base), "facts_sha256": file_sha256(args.facts),
        "corpus_manifest_sha256": corpus.digest, "seed": args.seed, "steps": args.steps,
        "batch": args.batch, "phase": phase, "arms": list(models), "diverse_prompts": args.diverse_prompts,
        "provenance": capture(("evaluation/duplex_growth_chain_targets.py",
                               "evaluation/duplex_weight_research.py", "evaluation/duplex_growth_data.py")),
    }
    write_json(args.output / "manifest.json", manifest)
    write_json(args.output / "initial.json", initial)
    history = []
    started = monotonic()
    for step in range(1, args.steps + 1):
        recent = {}
        for name, model in models.items():
            batch = select_batch(encoded[name], encoded_replay, corpus, seed=args.seed + step,
                                 batch=args.batch, length=96)
            recent[name] = train_step(model, optimizers[name], scalers[name], batch, device)
        if step % args.interval == 0 or step == args.steps:
            metrics = {name: evaluate(model, tokenizer, holdout, unknown, device, diverse=args.diverse_prompts)
                       for name, model in models.items()}
            history.append({"step": step, "loss": recent, "elapsed_seconds": monotonic() - started,
                            "results": metrics})
            write_json(args.output / "evaluations.json", history)
    write_json(args.output / "report.json", {"phase": "complete", "steps": args.steps,
                                             "elapsed_seconds": monotonic() - started,
                                             "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device)
                                             if device.type == "cuda" else 0})


if __name__ == "__main__":
    main()
