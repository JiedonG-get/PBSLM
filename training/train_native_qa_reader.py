"""Fine-tune native PBSLM on natural questions and extractive evidence spans."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F

from evaluation.provenance import capture
from models.duplex_lm import file_sha256, load_checkpoint
from models.native_qa_reader import FORMAT, NativeQAReader, load_native_reader
from runtime.duplex_tokens import DuplexTokenizer, START
from training.train_duplex_text import write_json


def encode_alignment(tokenizer, row, maximum=448):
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
    example = ids, target_start, target_end, question_tokens
    return example, context, [(first - context_begin, last - context_begin) for first, last in offsets]


def encode_example(tokenizer, row, maximum=448):
    example, _, _ = encode_alignment(tokenizer, row, maximum)
    return example


def batch_examples(examples, device):
    lengths = torch.tensor([len(row[0]) for row in examples])
    tokens = torch.zeros(len(examples), int(lengths.max()), dtype=torch.long, device=device)
    for index, row in enumerate(examples):
        tokens[index, :len(row[0])] = torch.tensor(row[0], device=device)
    starts = torch.tensor([row[1] for row in examples], device=device)
    ends = torch.tensor([row[2] for row in examples], device=device)
    questions = torch.tensor([row[3] for row in examples])
    return tokens, lengths, starts, ends, questions


def span_loss(logits, lengths, starts, ends, questions, margin_weight):
    opening, closing = logits.float().unbind(dim=-1)
    loss = (F.cross_entropy(opening, starts) + F.cross_entropy(closing, ends)) / 2
    if not margin_weight:
        return loss
    row = torch.arange(opening.shape[0], device=opening.device)
    position = torch.arange(opening.shape[1], device=opening.device)[None]
    context = ((position >= questions.to(opening.device)[:, None])
               & (position < lengths.to(opening.device)[:, None]))
    # Competing endpoints must define a valid span of at most 30 tokens.
    next_ends = F.max_pool1d(F.pad(closing.masked_fill(~context, -1e4)[:, None], (0, 29), value=-1e4),
                            kernel_size=30, stride=1).squeeze(1)
    competing = (opening + next_ends).masked_fill(~context, -1e4).max(dim=1).values
    null = opening[:, 0] + closing[:, 0]
    target = opening[row, starts] + closing[row, ends]
    gap = torch.where(starts != 0, target - null, null - competing)
    return loss + margin_weight * F.softplus(2 - gap).mean()


def teacher_loss(logits, positions, probabilities):
    # Tight supervision is accepted only where the teacher agrees with the label.
    log_probs = logits.float().transpose(1, 2).log_softmax(dim=-1)
    losses = -(log_probs.gather(2, positions) * probabilities).sum()
    count = probabilities.sum().clamp(min=1.)
    return losses / count


@torch.inference_mode()
def evaluate(model, examples, device, batch, margin_weight=0.):
    model.eval()
    losses = []
    exact = count = positive = positive_exact = negative = negative_exact = 0
    for offset in range(0, len(examples), batch):
        tokens, lengths, starts, ends, questions = batch_examples(examples[offset:offset + batch], device)
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            logits = model(tokens, lengths, questions)
            loss = span_loss(logits, lengths, starts, ends, questions, margin_weight)
        matched = (logits[..., 0].argmax(-1) == starts) & (logits[..., 1].argmax(-1) == ends)
        has_span = starts != 0
        exact += int(matched.sum())
        positive += int(has_span.sum())
        negative += int((~has_span).sum())
        positive_exact += int((matched & has_span).sum())
        negative_exact += int((matched & ~has_span).sum())
        count += len(tokens)
        losses.append(float(loss))
    model.train()
    return {"examples": count, "boundary_exact": exact, "loss": sum(losses) / len(losses),
            "positive_examples": positive, "positive_boundary_exact": positive_exact,
            "negative_examples": negative, "negative_null_exact": negative_exact}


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
    parser.add_argument("--shared-reverse", action="store_true")
    parser.add_argument("--positive-fraction", type=float)
    parser.add_argument("--span-margin-weight", type=float, default=0.)
    parser.add_argument("--teacher-targets", type=Path)
    parser.add_argument("--teacher-weight", type=float, default=.0)
    args = parser.parse_args()
    if min(args.steps, args.batch, args.length) < 1:
        parser.error("positive training dimensions are required")
    if args.positive_fraction is not None and not 0 < args.positive_fraction < 1:
        parser.error("positive-fraction must be strictly between zero and one")
    if not 0 <= args.span_margin_weight < float("inf"):
        parser.error("span-margin-weight must be finite and nonnegative")
    if (args.teacher_targets is None) != (args.teacher_weight == 0) or not 0 <= args.teacher_weight < float("inf"):
        parser.error("teacher targets require a strictly positive finite teacher weight")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed + 1)
    args.output.mkdir(parents=True, exist_ok=False)
    tokenizer = DuplexTokenizer.load(args.tokenizer)
    tokenizer_hash = file_sha256(args.tokenizer)
    if args.initial_reader is None:
        backbone, _ = load_checkpoint(args.base, args.tokenizer)
        model = NativeQAReader(backbone, query_attention=args.query_attention,
                               shared_reverse=args.shared_reverse).to(args.device)
    else:
        model, initial = load_native_reader(args.initial_reader, args.device)
        if initial["settings"]["tokenizer_sha256"] != tokenizer_hash:
            raise ValueError("the initial reader was trained with a different tokenizer")
        if args.query_attention and not model.query_attention:
            raise ValueError("the initial reader does not have question attention")
        if args.shared_reverse:
            model.shared_reverse = True
        model.train()
    training_rows = pq.read_table(args.training, columns=["question", "context", "answers"]).to_pylist()
    validation_rows = pq.read_table(args.validation, columns=["question", "context", "answers"]).to_pylist()
    rng.shuffle(validation_rows)
    training = [encode_example(tokenizer, row, args.length) for row in training_rows]
    validation = [encode_example(tokenizer, row, args.length) for row in validation_rows[:1024]]
    del training_rows, validation_rows
    teacher = None
    training_hash = file_sha256(args.training)
    if args.teacher_targets is not None:
        with np.load(args.teacher_targets, allow_pickle=False) as archive:
            if (str(archive["training_sha256"]) != training_hash or str(archive["tokenizer_sha256"]) != tokenizer_hash
                    or int(archive["maximum_tokens"]) != args.length):
                raise ValueError("teacher targets do not match training data and tokenization")
            positions, probabilities = archive["positions"], archive["probabilities"]
        if (positions.shape != probabilities.shape or positions.ndim != 3 or positions.size == 0
                or positions.shape[:2] != (len(training), 2)
                or not np.issubdtype(positions.dtype, np.integer)
                or positions.min() < 0 or positions.max() >= args.length
                or not np.isfinite(probabilities).all() or (probabilities < 0).any()):
            raise ValueError("invalid sparse teacher targets")
        bounds = np.array([len(example[0]) for example in training])
        if (positions >= bounds[:, None, None]).any():
            raise ValueError("teacher targets point outside training examples")
        teacher = positions, probabilities
    positive_count = None
    if args.positive_fraction is not None:
        positives = [index for index, example in enumerate(training) if example[1] != 0]
        negatives = [index for index, example in enumerate(training) if example[1] == 0]
        if args.batch < 2 or not positives or not negatives:
            raise ValueError("stratified sampling requires both label classes and at least two examples per batch")
        positive_count = min(args.batch - 1, max(1, round(args.positive_fraction * args.batch)))
    settings = {"base_sha256": file_sha256(args.base or args.initial_reader), "initial_reader": args.initial_reader is not None,
                "training_sha256": training_hash,
                "validation_sha256": file_sha256(args.validation), "tokenizer_sha256": tokenizer_hash,
                "seed": args.seed, "steps": args.steps, "batch": args.batch, "maximum_tokens": args.length,
                "training_examples": len(training), "parameters": sum(p.numel() for p in model.parameters()),
                "query_attention": model.query_attention,
                "shared_reverse": model.shared_reverse,
                "learning_rate": args.lr, "positive_per_batch": positive_count,
                "span_margin_weight": args.span_margin_weight,
                "teacher_weight": args.teacher_weight,
                "teacher_targets_sha256": file_sha256(args.teacher_targets) if teacher is not None else None,
                "provenance": capture(("training/train_native_qa_reader.py", "models/native_qa_reader.py", "models/parallel_stream.py"))}
    write_json(args.output / "run.json", settings)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler(args.device, enabled=args.device == "cuda")
    best = float("inf")
    began = perf_counter()
    for step in range(1, args.steps + 1):
        if positive_count is None:
            chosen = [rng.randrange(len(training)) for _ in range(args.batch)]
        else:
            chosen = rng.choices(positives, k=positive_count) + rng.choices(negatives, k=args.batch - positive_count)
            rng.shuffle(chosen)
        tokens, lengths, starts, ends, questions = batch_examples([training[index] for index in chosen], args.device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(args.device, dtype=torch.float16, enabled=args.device == "cuda"):
            logits = model(tokens, lengths, questions)
            loss = span_loss(logits, lengths, starts, ends, questions, args.span_margin_weight)
            if teacher is not None:
                positions = torch.as_tensor(teacher[0][chosen], dtype=torch.long, device=args.device)
                probabilities = torch.as_tensor(teacher[1][chosen], dtype=torch.float32, device=args.device)
                loss = loss + args.teacher_weight * teacher_loss(logits, positions, probabilities)
        if not torch.isfinite(loss):
            raise FloatingPointError("native reading loss became nonfinite")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        scaler.step(optimizer)
        scaler.update()
        if step == 1 or step % 500 == 0 or step == args.steps:
            measured = evaluate(model, validation, args.device, args.batch, args.span_margin_weight)
            if measured["loss"] < best:
                best = measured["loss"]
                torch.save({"format": FORMAT, "config": asdict(model.backbone.config), "reader_width": model.reader_width,
                            "query_attention": model.query_attention,
                            "shared_reverse": model.shared_reverse,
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
