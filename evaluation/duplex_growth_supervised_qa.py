"""Measure supervised real-question retention and transfer after dense widening."""

import argparse
from copy import deepcopy
from pathlib import Path
from time import monotonic

import torch

from evaluation.audit_duplex_growth_open_qa import select_questions
from evaluation.duplex_weight_research import encode_examples, predict, select_batch, train_step
from evaluation.open_qa_data import questions, select_development
from evaluation.provenance import capture
from models.duplex_growth import widen_feed_forward
from models.duplex_lm import file_sha256, load_checkpoint
from runtime.duplex_tokens import DuplexTokenizer
from runtime.open_qa import benchmark_normalizer, exact_match
from training.train_duplex_text import TextBatches, write_json


DATASETS = ("nq_open", "trivia_qa")


def question_text(item):
    return item["question"].strip().rstrip("?") + "?"


def ingest(train, validation, tokenizer, dataset, count):
    known_validation = questions(validation, dataset, merge_normalized=True)
    rows = questions(train, dataset, merge_normalized=True)
    candidates = []
    for row in rows:
        aliases = [alias.strip() for alias in row["aliases"] if alias and alias.strip()]
        if aliases:
            answer = min(aliases, key=lambda item: (len(tokenizer.encode(" " + item)), len(item), item.casefold()))
            if len(tokenizer.encode(" " + answer)) <= 12:
                candidates.append({**row, "answer": answer})
    return select_development(candidates, (row["question"] for row in known_validation), limit=count)


@torch.inference_mode()
def evaluate(model, tokenizer, groups, device):
    model.eval()
    results = {}
    for dataset in DATASETS:
        normalize = benchmark_normalizer(dataset)
        results[dataset] = {}
        for name, rows in groups[dataset].items():
            prompts = [f"Please answer briefly.\n{question_text(row)}\nAnswer:"
                       if name == "seen_question_new_wrapper" else f"Question: {question_text(row)}\nAnswer:"
                       for row in rows]
            outputs = predict(model, tokenizer, prompts, device, steps=24, stop_at_end=True)
            cases = []
            for row, output in zip(rows, outputs, strict=True):
                answer = output.strip().partition("\n")[0]
                cases.append({"id": row["id"], "question": row["question"], "aliases": row["aliases"],
                              "output": output, "correct": exact_match(answer, row["aliases"], normalize=normalize)})
            results[dataset][name] = {
                "count": len(cases), "correct": sum(row["correct"] for row in cases), "cases": cases,
            }
    model.train()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "corpus", "nq-open-train", "nq-open-validation",
                 "trivia-qa-train", "trivia-qa-validation", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--interval", type=int, default=1000)
    parser.add_argument("--extra", type=int, default=256)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--train-count", type=int, default=384)
    parser.add_argument("--test-count", type=int, default=128)
    parser.add_argument("--seed", type=int, default=812365)
    args = parser.parse_args()
    if min(args.steps, args.interval, args.extra, args.train_count, args.test_count, args.batch) < 1 or args.batch % 2:
        parser.error("counts and width must be positive and batch size must be even")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)

    corpus = TextBatches(args.corpus)
    tokenizer = DuplexTokenizer.load(corpus.tokenizer_path)
    base, loaded = load_checkpoint(args.base, corpus.tokenizer_path)
    del loaded
    arms = {"same_width": base, "grown": deepcopy(base)}
    widen_feed_forward(arms["grown"], args.extra)
    splits = {
        "nq_open": (args.nq_open_train, args.nq_open_validation),
        "trivia_qa": (args.trivia_qa_train, args.trivia_qa_validation),
    }
    train, groups = {}, {}
    for dataset, (train_file, validation_file) in splits.items():
        train[dataset] = ingest(train_file, validation_file, tokenizer, dataset, args.train_count)
        groups[dataset] = {"heldout_questions": select_questions(dataset, validation_file, args.test_count),
                           "seen_question_new_wrapper": train[dataset][:args.test_count]}
    examples = [encode_examples(tokenizer, [(f"Question: {question_text(row)}\nAnswer:", " " + row["answer"])
                                             for row in train[dataset]], base.config.window)
                for dataset in DATASETS]
    write_json(args.output / "data.json", {"training": train, "evaluation": groups})

    device = torch.device(args.device)
    for model in arms.values():
        model.to(device)
    optimizers = {name: torch.optim.AdamW(model.parameters(), lr=9e-5, fused=device.type == "cuda")
                  for name, model in arms.items()}
    scalers = {name: torch.amp.GradScaler(device.type, enabled=device.type == "cuda") for name in arms}
    manifest = {"base_sha256": file_sha256(args.base), "corpus_manifest_sha256": corpus.digest,
                "dataset_file_sha256": {name: {"train": file_sha256(train_path), "validation": file_sha256(valid_path)}
                                        for name, (train_path, valid_path) in splits.items()},
                "steps": args.steps, "seed": args.seed, "batch": args.batch, "growth_per_layer": args.extra,
                "data_sha256": file_sha256(args.output / "data.json"),
                "parameters": {name: sum(parameter.numel() for parameter in model.parameters())
                               for name, model in arms.items()},
                "provenance": capture(("evaluation/duplex_growth_supervised_qa.py",
                                       "evaluation/duplex_weight_research.py", "evaluation/open_qa_data.py"))}
    write_json(args.output / "manifest.json", manifest)
    history = [{"step": 0, "results": {name: evaluate(model, tokenizer, groups, device)
                                       for name, model in arms.items()}}]
    write_json(args.output / "evaluations.json", history)
    started = monotonic()
    for step in range(1, args.steps + 1):
        batch = select_batch(*examples, corpus, seed=args.seed + step, batch=args.batch, length=96)
        recent = {name: train_step(model, optimizers[name], scalers[name], batch, device)
                  for name, model in arms.items()}
        if step % args.interval == 0 or step == args.steps:
            history.append({"step": step, "latest_loss": recent, "elapsed_seconds": monotonic() - started,
                            "results": {name: evaluate(model, tokenizer, groups, device)
                                        for name, model in arms.items()}})
            write_json(args.output / "evaluations.json", history)
    write_json(args.output / "report.json", {"phase": "complete", "elapsed_seconds": monotonic() - started,
                                             "steps": args.steps})


if __name__ == "__main__":
    main()
