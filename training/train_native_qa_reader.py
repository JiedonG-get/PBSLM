"""Fine-tune native PBSLM on natural questions and extractive evidence spans."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
from time import perf_counter

import pyarrow.parquet as pq
import torch
from torch.nn import functional as F

from evaluation.provenance import capture
from models.duplex_lm import file_sha256, load_checkpoint
from models.native_qa_reader import FORMAT, NativeQAReader, load_native_reader
from runtime.duplex_tokens import DuplexTokenizer, START
from training.train_duplex_text import write_json


def encode_example(tokenizer, row, maximum=448):
    question, context = row["question"], row["context"]
    answers = row["answers"]
    answer = answers["text"][0] if answers["text"] else None
    begin = answers["answer_start"][0] if answer else None
    if answer and begin > 400:
        left = max(0, begin - 300)
        context = context[left:left + 1600]
        begin -= left
    combined = f"Question: {question}\nContext: {context}"
    context_begin = len(combined) - len(context)
    encoded = tokenizer.encode_with_offsets(combined)
    ids = [START, *encoded.ids[:maximum - 1]]
    offsets = [(0, 0), *encoded.offsets[:maximum - 1]]
    target_start = target_end = 0
    if answer:
        answer_first, answer_last = context_begin + begin, context_begin + begin + len(answer)
        matching = [index for index, (first, last) in enumerate(offsets) if first < answer_last and last > answer_first]
        if matching and offsets[matching[-1]][1] >= answer_last:
            target_start, target_end = matching[0], matching[-1]
    question_tokens = sum(last <= context_begin for first, last in offsets)
    return ids, target_start, target_end, question_tokens


def batch_examples(examples, device):
    lengths = torch.tensor([len(row[0]) for row in examples])
    tokens = torch.zeros(len(examples), int(lengths.max()), dtype=torch.long, device=device)
    for index, row in enumerate(examples):
        tokens[index, :len(row[0])] = torch.tensor(row[0], device=device)
    starts = torch.tensor([row[1] for row in examples], device=device)
    ends = torch.tensor([row[2] for row in examples], device=device)
    questions = torch.tensor([row[3] for row in examples])
    return tokens, lengths, starts, ends, questions


@torch.inference_mode()
def evaluate(model, examples, device, batch):
    model.eval()
    losses = []
    exact = count = 0
    for offset in range(0, len(examples), batch):
        tokens, lengths, starts, ends, questions = batch_examples(examples[offset:offset + batch], device)
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            logits = model(tokens, lengths, questions)
            loss = (F.cross_entropy(logits[..., 0].float(), starts) + F.cross_entropy(logits[..., 1].float(), ends)) / 2
        exact += int(((logits[..., 0].argmax(-1) == starts) & (logits[..., 1].argmax(-1) == ends)).sum())
        count += len(tokens)
        losses.append(float(loss))
    model.train()
    return {"examples": count, "boundary_exact": exact, "loss": sum(losses) / len(losses)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--base", type=Path)
    source.add_argument("--initial-reader", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=15000)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--length", type=int, default=448)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=519183)
    parser.add_argument("--lr", type=float, default=.0001)
    parser.add_argument("--query-attention", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.batch, args.length) < 1:
        parser.error("positive training dimensions are required")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed + 1)
    args.output.mkdir(parents=True, exist_ok=False)
    tokenizer = DuplexTokenizer.load(args.tokenizer)
    tokenizer_hash = file_sha256(args.tokenizer)
    if args.initial_reader is None:
        backbone, _ = load_checkpoint(args.base, args.tokenizer)
        model = NativeQAReader(backbone, query_attention=args.query_attention).to(args.device)
    else:
        model, initial = load_native_reader(args.initial_reader, args.device)
        if initial["settings"]["tokenizer_sha256"] != tokenizer_hash:
            raise ValueError("the initial reader was trained with a different tokenizer")
        if args.query_attention and not model.query_attention:
            raise ValueError("the initial reader does not have question attention")
        model.train()
    training_rows = pq.read_table(args.training, columns=["question", "context", "answers"]).to_pylist()
    validation_rows = pq.read_table(args.validation, columns=["question", "context", "answers"]).to_pylist()
    rng.shuffle(validation_rows)
    training = [encode_example(tokenizer, row, args.length) for row in training_rows]
    validation = [encode_example(tokenizer, row, args.length) for row in validation_rows[:1024]]
    del training_rows, validation_rows
    settings = {"base_sha256": file_sha256(args.base or args.initial_reader), "initial_reader": args.initial_reader is not None,
                "training_sha256": file_sha256(args.training),
                "validation_sha256": file_sha256(args.validation), "tokenizer_sha256": tokenizer_hash,
                "seed": args.seed, "steps": args.steps, "batch": args.batch, "maximum_tokens": args.length,
                "training_examples": len(training), "parameters": sum(p.numel() for p in model.parameters()),
                "query_attention": model.query_attention,
                "provenance": capture(("training/train_native_qa_reader.py", "models/native_qa_reader.py", "models/parallel_stream.py"))}
    write_json(args.output / "run.json", settings)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler(args.device, enabled=args.device == "cuda")
    best = float("inf")
    began = perf_counter()
    for step in range(1, args.steps + 1):
        chosen = [training[rng.randrange(len(training))] for _ in range(args.batch)]
        tokens, lengths, starts, ends, questions = batch_examples(chosen, args.device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(args.device, dtype=torch.float16, enabled=args.device == "cuda"):
            logits = model(tokens, lengths, questions)
            loss = (F.cross_entropy(logits[..., 0].float(), starts) + F.cross_entropy(logits[..., 1].float(), ends)) / 2
        if not torch.isfinite(loss):
            raise FloatingPointError("native reading loss became nonfinite")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        scaler.step(optimizer)
        scaler.update()
        if step == 1 or step % 500 == 0 or step == args.steps:
            measured = evaluate(model, validation, args.device, args.batch)
            if measured["loss"] < best:
                best = measured["loss"]
                torch.save({"format": FORMAT, "config": asdict(model.backbone.config), "reader_width": model.reader_width,
                            "query_attention": model.query_attention,
                            "model": model.state_dict(), "step": step, "settings": settings,
                            "validation": measured}, args.output / "best.tmp")
                (args.output / "best.tmp").replace(args.output / "best.pt")
            row = {"step": step, "seconds": perf_counter() - began, "train_loss": float(loss.detach()),
                   "validation": measured, "peak_cuda_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else 0}
            with (args.output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")
            write_json(args.output / "status.json", {"phase": "running", **row})
            print(row, flush=True)
    write_json(args.output / "report.json", {"phase": "finished", "settings": settings,
               "seconds": perf_counter() - began, "best_sha256": file_sha256(args.output / "best.pt"),
               "best_file_bytes": (args.output / "best.pt").stat().st_size})


if __name__ == "__main__":
    main()
