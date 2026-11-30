"""Run a fixed zero-shot closed-book smoke audit on public QA validation questions."""

import argparse
from hashlib import sha256
from pathlib import Path

import torch

from evaluation.duplex_weight_research import predict
from evaluation.open_qa_data import questions
from models.duplex_lm import file_sha256, load_checkpoint
from runtime.duplex_tokens import DuplexTokenizer
from runtime.open_qa import benchmark_normalizer, exact_match, token_f1
from training.train_duplex_text import write_json


def select_questions(dataset, validation_file, count):
    rows = questions(validation_file, dataset, merge_normalized=True)
    rows = sorted((row for row in rows if row["split"] == "test"),
                  key=lambda row: sha256(f"pbs-growth-open-qa-v1:{row['id']}".encode()).digest())
    if len(rows) < count:
        raise ValueError(f"only {len(rows)} held-out questions are available")
    return rows[:count]


def audit(model, tokenizer, rows, dataset, device):
    prompts = [row["question"].strip().rstrip("?") + "?\nAnswer:" for row in rows]
    guesses = predict(model, tokenizer, prompts, device, steps=16)
    normalize = benchmark_normalizer(dataset)
    samples = []
    for row, guess in zip(rows, guesses, strict=True):
        first_line = next((line.strip() for line in guess.splitlines() if line.strip()), "")
        first_sentence = first_line.partition(". ")[0]
        samples.append({
            "id": row["id"], "question": row["question"], "aliases": row["aliases"],
            "continuation": guess, "answer": first_sentence,
            "exact_match": exact_match(first_sentence, row["aliases"], normalize=normalize),
            "token_f1": token_f1(first_sentence, row["aliases"], normalize=normalize),
        })
    return {
        "questions": len(samples), "correct": sum(row["exact_match"] for row in samples),
        "mean_token_f1": sum(row["token_f1"] for row in samples) / len(samples),
        "nonempty_answers": sum(bool(row["answer"]) for row in samples), "examples": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--same-width", type=Path, required=True)
    parser.add_argument("--grown", type=Path, required=True)
    parser.add_argument("--nq-open", type=Path, required=True)
    parser.add_argument("--trivia-qa", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("question count must be positive")
    torch.set_num_threads(2)

    datasets = {"nq_open": args.nq_open, "trivia_qa": args.trivia_qa}
    rows = {name: select_questions(name, path, args.count) for name, path in datasets.items()}
    device = torch.device(args.device)
    tokenizer = DuplexTokenizer.load(args.tokenizer)
    arms = {}
    for arm, checkpoint in (("same_width", args.same_width), ("grown", args.grown)):
        model, saved = load_checkpoint(checkpoint, args.tokenizer)
        phase = saved["progress"]["phase"]
        del saved
        model.to(device).eval()
        arms[arm] = {
            "phase": phase, "checkpoint_sha256": file_sha256(checkpoint),
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "datasets": {name: audit(model, tokenizer, cases, name, device) for name, cases in rows.items()},
        }
        del model
    if arms["same_width"]["phase"] != arms["grown"]["phase"]:
        raise ValueError("the compared checkpoints belong to different stages")
    write_json(args.output, {
        "questions_per_dataset": args.count,
        "validation_file_sha256": {name: file_sha256(path) for name, path in datasets.items()},
        "few_shot_examples": 0, "max_generated_tokens": 16, "arms": arms,
    })


if __name__ == "__main__":
    main()
