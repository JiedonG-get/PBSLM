"""Train a small candidate verifier from grouped, held-out passage distinctions."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
from time import perf_counter

import pyarrow.parquet as pq
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from evaluation.provenance import capture
from models.file_hash import file_sha256
from runtime.open_qa import ExtractiveReader, normalized
from runtime.open_qa_reranker import PassageReranker, verifier_prompt
from training.train_duplex_text import write_json


@torch.inference_mode()
def scored_examples(reader, source):
    rows = pq.read_table(source, columns=["id", "question", "context", "answers"]).to_pylist()
    known = {row["id"]: {normalized(answer) for answer in row["answers"]["text"]}
             for row in rows if row["answers"]["text"]}
    result = []
    counts = Counter()
    for start in range(0, len(rows), 24):
        batch = rows[start:start + 24]
        encoded = reader.tokenizer([row["question"] for row in batch], [row["context"] for row in batch],
                                   padding=True, truncation="only_second", max_length=384,
                                   return_offsets_mapping=True, return_tensors="pt")
        offsets = encoded.pop("offset_mapping").tolist()
        segments = [encoded.sequence_ids(index) for index in range(len(batch))]
        out = reader.model(**{name: value.to(reader.device) for name, value in encoded.items()})
        openings, closings = out.start_logits.float().cpu(), out.end_logits.float().cpu()
        for index, row in enumerate(batch):
            text = row["context"]
            gold = row["answers"]["text"]
            for answer in gold:
                result.append((row["question"], answer, text, 1.))
                counts["positive"] += 1
            valid = [position for position, segment in enumerate(segments[index])
                     if segment == 1 and offsets[index][position][0] < offsets[index][position][1]]
            first = sorted(valid, key=lambda position: -float(openings[index, position]))[:12]
            last = sorted(valid, key=lambda position: -float(closings[index, position]))[:12]
            candidates = [(float(openings[index, left] + closings[index, right]), left, right)
                          for left in first for right in last if left <= right < left + 20]
            forbidden = known.get(row["id"], set())
            for _, left, right in sorted(candidates, reverse=True):
                answer = text[offsets[index][left][0]:offsets[index][right][1]]
                flat = normalized(answer)
                if flat and len(answer) <= 100 and flat not in forbidden:
                    result.append((row["question"], answer, text, 0.))
                    counts["wrong_span_in_positive" if gold else "span_in_hard_negative"] += 1
                    break
        if start % 1200 == 0:
            print({"source": source.name, "rows": start + len(batch), "counts": dict(counts)}, flush=True)
    return result, dict(counts)


def logits(model, batch):
    inputs = model.tokenizer([verifier_prompt(question, answer) for question, answer, _, _ in batch],
                             [text for _, _, text, _ in batch], padding=True, truncation=True,
                             max_length=256, return_tensors="pt")
    target = torch.tensor([label for _, _, _, label in batch], device=model.device)
    with torch.autocast(model.device, dtype=torch.float16):
        scores = model.model(**{name: value.to(model.device) for name, value in inputs.items()}).logits.float().flatten()
    return scores, target


@torch.inference_mode()
def check(model, rows):
    model.model.eval()
    stats = Counter()
    loss_sum = 0.
    for first in range(0, len(rows), 32):
        scores, target = logits(model, rows[first:first + 32])
        yes = scores >= 0
        truth = target.bool()
        stats.update(positive=int(truth.sum()), negative=int((~truth).sum()),
                     true_positive=int((yes & truth).sum()), false_positive=int((yes & ~truth).sum()))
        loss_sum += float(F.binary_cross_entropy_with_logits(scores, target, reduction="sum"))
    return {"loss": loss_sum / len(rows), **stats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1500)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("training steps must be positive")
    torch.set_num_threads(2)
    torch.manual_seed(93580)
    rng = random.Random(93580)
    started = perf_counter()
    teacher = ExtractiveReader(args.teacher, device="cuda")
    training, train_counts = scored_examples(teacher, args.training)
    validation, validation_counts = scored_examples(teacher, args.validation)
    del teacher
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = PassageReranker(args.source, device="cuda")
    model.model.float()
    positives = [row for row in training if row[-1]]
    negatives = [row for row in training if not row[-1]]
    if not positives or not negatives or not validation:
        raise ValueError("supervised verification requires positive, negative and validation evidence")
    optimizer = torch.optim.AdamW(model.model.parameters(), lr=3e-5)
    scaler = torch.amp.GradScaler("cuda")
    args.output.mkdir(parents=True, exist_ok=False)
    model.model.config.save_pretrained(args.output)
    model.tokenizer.save_pretrained(args.output)
    settings = {"seed": 93580, "steps": args.steps, "parameters": model.parameters,
                "training_sha256": file_sha256(args.training), "validation_sha256": file_sha256(args.validation),
                "base_sha256": file_sha256(args.source / "model.safetensors"),
                "teacher_sha256": file_sha256(args.teacher / "model.safetensors"),
                "training": train_counts, "validation": validation_counts,
                "provenance": capture(("training/train_open_qa_verifier.py", "runtime/open_qa_reranker.py"))}
    write_json(args.output / "run.json", settings)
    best = float("inf")
    for step in range(1, args.steps + 1):
        batch = rng.choices(positives, k=16) + rng.choices(negatives, k=16)
        rng.shuffle(batch)
        model.model.train()
        optimizer.zero_grad(set_to_none=True)
        scores, target = logits(model, batch)
        loss = F.binary_cross_entropy_with_logits(scores, target)
        if not torch.isfinite(loss):
            raise FloatingPointError("candidate verifier loss became nonfinite")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.model.parameters(), 1.)
        scaler.step(optimizer)
        scaler.update()
        if step == 1 or step % 300 == 0 or step == args.steps:
            result = check(model, validation)
            status = {"step": step, "validation": result, "peak_cuda_bytes": torch.cuda.max_memory_allocated()}
            if result["loss"] < best:
                target_file = args.output / "model.safetensors"
                pending = target_file.with_suffix(".pending")
                save_file({name: value.detach().cpu().contiguous() for name, value in model.model.state_dict().items()},
                          pending, metadata={"format": "pt"})
                pending.replace(target_file)
                best = result["loss"]
            with (args.output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(status) + "\n")
            write_json(args.output / "status.json", {"phase": "running", **status})
            print(status, flush=True)
    write_json(args.output / "report.json", {"phase": "finished", "settings": settings,
                "seconds": perf_counter() - started, "best_sha256": file_sha256(args.output / "model.safetensors")})


if __name__ == "__main__":
    main()
