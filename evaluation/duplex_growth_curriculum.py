"""Compare example diversity and ordering under a fixed relation-path batch budget."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import random
from time import monotonic

import torch

from evaluation.duplex_growth_chain_targets import evaluate, paths, target_rows, training_prompts
from evaluation.duplex_weight_research import encode_examples, select_batch, train_step
from evaluation.provenance import capture
from models.duplex_lm import file_sha256, load_checkpoint
from runtime.duplex_tokens import DuplexTokenizer
from training.train_duplex_text import TextBatches, write_json


def schedules(steps, seed):
    quarter = steps // 4
    prefix = ["edges"] * quarter + ["paths"] * quarter
    mixed_prefix = prefix.copy()
    random.Random(seed).shuffle(mixed_prefix)
    tail = ["edges", "paths"] * quarter
    return {"mixed": mixed_prefix + tail, "curriculum": prefix + tail}


def practice_batches(rows, *, count, batch, seed):
    rng = random.Random(seed)
    return [rng.choices(rows, k=batch) for _ in range(count)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "corpus", "facts", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--interval", type=int, default=500)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=792451)
    parser.add_argument("--semantic-paraphrases", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.interval, args.batch) < 1 or args.steps % 4 or args.batch % 2:
        parser.error("use positive values, a step count divisible by four and an even batch size")

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    corpus = TextBatches(args.corpus)
    tokenizer = DuplexTokenizer.load(corpus.tokenizer_path)
    base, checkpoint = load_checkpoint(args.base, corpus.tokenizer_path)
    del checkpoint
    facts = json.loads(args.facts.read_bytes())
    replay, all_paths, holdout, train_unknown = paths(facts, phase=2)
    small_paths = random.Random(args.seed).sample(all_paths, k=len(all_paths) // 2)
    selected = {
        "small": target_rows(small_paths, emit_path=True, diverse=True),
        "large": target_rows(all_paths, emit_path=True, diverse=True),
    }
    replay.extend((prompt, " Unknown.") for station in train_unknown
                  for prompt in training_prompts(station, diverse=True)[1:])
    encoded_replay = encode_examples(tokenizer, replay, base.config.window)
    curriculum = schedules(args.steps, args.seed + 1)
    practice = {
        "edges": practice_batches(encoded_replay, count=args.steps // 2, batch=args.batch // 2, seed=args.seed + 2),
        **{size: practice_batches(encode_examples(tokenizer, rows, base.config.window), count=args.steps // 2,
                                  batch=args.batch // 2, seed=args.seed + 3) for size, rows in selected.items()},
    }
    write_json(args.output / "data.json", {
        "edge_and_refusal_replay": replay, "path_training": selected, "holdout": holdout,
        "unknown_holdout": facts["unknown"], "schedules": curriculum,
    })
    device = torch.device(args.device)
    models = {(order, size): deepcopy(base).to(device) for order in curriculum for size in selected}
    optimizers = {key: torch.optim.AdamW(model.parameters(), lr=9e-5, fused=device.type == "cuda")
                  for key, model in models.items()}
    scalers = {key: torch.amp.GradScaler(device.type, enabled=device.type == "cuda") for key in models}
    base.to(device)
    eval_options = {"diverse": True, "semantic_paraphrases": args.semantic_paraphrases}
    write_json(args.output / "initial.json", evaluate(base, tokenizer, holdout, facts["unknown"], device,
                                                      **eval_options))
    del base
    manifest = {
        "base_sha256": file_sha256(args.base), "facts_sha256": file_sha256(args.facts),
        "corpus_manifest_sha256": corpus.digest, "data_sha256": file_sha256(args.output / "data.json"),
        "seed": args.seed, "steps": args.steps, "batch": args.batch, "semantic_paraphrases": args.semantic_paraphrases,
        "training_combinations": {"small": len(small_paths), "large": len(all_paths)},
        "replay_scope": "single-hop relation sentences and labeled refusals",
        "provenance": capture(("evaluation/duplex_growth_curriculum.py",
                               "evaluation/duplex_growth_chain_targets.py", "evaluation/duplex_weight_research.py")),
    }
    write_json(args.output / "manifest.json", manifest)
    positions = {order: {"paths": 0, "edges": 0} for order in curriculum}
    start = monotonic()
    history = []
    for step in range(args.steps):
        replay_rows, prose = select_batch(encoded_replay, encoded_replay, corpus, seed=args.seed + 100 + step,
                                          batch=args.batch, length=96)
        recent = {}
        for (order, size), model in models.items():
            kind = curriculum[order][step]
            index = positions[order][kind]
            examples = practice[size if kind == "paths" else kind][index]
            factual = examples + replay_rows[args.batch // 2:]
            key = (order, size)
            recent[f"{order}_{size}"] = train_step(model, optimizers[key], scalers[key], (factual, prose), device)
        for order, sequence in curriculum.items():
            positions[order][sequence[step]] += 1
        if (step + 1) % args.interval == 0 or step + 1 == args.steps:
            metrics = {f"{order}_{size}": evaluate(model, tokenizer, holdout, facts["unknown"], device, **eval_options)
                       for (order, size), model in models.items()}
            history.append({"step": step + 1, "elapsed_seconds": monotonic() - start, "recent_loss": recent,
                            "results": metrics})
            write_json(args.output / "evaluations.json", history)
    write_json(args.output / "report.json", {
        "phase": "complete", "steps": args.steps, "elapsed_seconds": monotonic() - start,
        "practice_batches_per_arm": positions,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
    })


if __name__ == "__main__":
    main()
