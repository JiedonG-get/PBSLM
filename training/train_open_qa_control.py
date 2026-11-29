"""Fit the public extractive control to the native reader's disjoint evidence."""

import argparse
import gzip
import json
from pathlib import Path
import random
import shutil
from time import perf_counter

import pyarrow.parquet as pq
import torch

from evaluation.provenance import capture
from models.file_hash import file_sha256
from runtime.open_qa import ExtractiveReader, normalized
from training.train_duplex_text import write_json
from training.train_native_qa_reader import span_loss


def batch(reader, rows, length):
    encoded = reader.tokenizer([item["question"] for item in rows], [item["context"] for item in rows],
                               padding=True, truncation="only_second", max_length=length,
                               return_offsets_mapping=True, return_tensors="pt")
    offsets = encoded.pop("offset_mapping").tolist()
    starts, ends, prefixes, lengths = [], [], [], []
    for index, (item, coords) in enumerate(zip(rows, offsets, strict=True)):
        context = [position for position, segment in enumerate(encoded.sequence_ids(index)) if segment == 1]
        limit = int(encoded["attention_mask"][index].sum())
        prefixes.append(context[0] if context else limit)
        lengths.append(context[-1] + 1 if context else limit)
        annotations = item["answers"]
        span = []
        if annotations["text"]:
            start = annotations["answer_start"][0]
            stop = start + len(annotations["text"][0])
            span = [position for position in context if coords[position][0] < stop and coords[position][1] > start]
            if span and (coords[span[0]][0] > start or coords[span[-1]][1] < stop):
                span = []
        starts.append(span[0] if span else 0)
        ends.append(span[-1] if span else 0)
    inputs = {key: value.to(reader.device) for key, value in encoded.items()}
    return (inputs, torch.tensor(lengths, device=reader.device), torch.tensor(starts, device=reader.device),
            torch.tensor(ends, device=reader.device), torch.tensor(prefixes, device=reader.device))


def score(reader, rows, length):
    inputs, sizes, starts, ends, prefixes = batch(reader, rows, length)
    with torch.autocast(reader.device, dtype=torch.float16):
        output = reader.model(**inputs)
        logits = torch.stack((output.start_logits, output.end_logits), dim=-1)
        logits = logits.masked_fill(~inputs["attention_mask"].bool()[..., None], -1e4)
        loss = span_loss(logits, sizes, starts, ends, prefixes, .35)
    return loss, logits, starts, ends


@torch.inference_mode()
def validate(reader, rows, batch_size, length):
    reader.model.eval()
    exact = positives = true_positives = 0
    total_loss = 0.
    for offset in range(0, len(rows), batch_size):
        chosen = rows[offset:offset + batch_size]
        loss, logits, starts, ends = score(reader, chosen, length)
        correct = (logits[..., 0].argmax(-1) == starts) & (logits[..., 1].argmax(-1) == ends)
        exact += int(correct.sum())
        positives += int((starts != 0).sum())
        true_positives += int((correct & (starts != 0)).sum())
        total_loss += float(loss) * len(chosen)
    return {"loss": total_loss / len(rows), "examples": len(rows), "boundary_exact": exact,
            "positive_examples": positives, "positive_boundary_exact": true_positives}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--exclude-questions", type=Path, nargs="*", default=())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--seed", type=int, default=519183)
    args = parser.parse_args()
    if args.steps < 1 or args.batch < 2 or args.batch % 2:
        parser.error("positive steps and an even batch size of at least two required")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed + 1)
    columns = ("question", "context", "answers")
    excluded = set()
    for path in args.exclude_questions:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            excluded.update(normalized(row["question"]) for row in map(json.loads, stream))
    positives, negatives = [], []
    excluded_counts = {"training": 0, "validation": 0}
    for row in pq.read_table(args.training, columns=list(columns)).to_pylist():
        if normalized(row["question"]) in excluded:
            excluded_counts["training"] += 1
            continue
        (positives if row["answers"]["text"] else negatives).append(row)
    validation = []
    for row in pq.read_table(args.validation, columns=list(columns)).to_pylist():
        if normalized(row["question"]) in excluded:
            excluded_counts["validation"] += 1
            continue
        validation.append(row)
    rng.shuffle(validation)
    validation = validation[:1024]
    if not positives or not negatives or not validation:
        raise ValueError("training requires both kinds of evidence and an independent validation partition")
    reader = ExtractiveReader(args.source, device="cuda")
    reader.model.float()
    lower = reader.model.base_model
    lower.embeddings.requires_grad_(False)
    lower.encoder.layer[:3].requires_grad_(False)
    trainable = [parameter for parameter in reader.model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=2e-5)
    scaler = torch.amp.GradScaler("cuda")
    length = 384
    args.output.mkdir(parents=True, exist_ok=False)
    target = args.output / "reader"
    target.mkdir()
    reader.tokenizer.save_pretrained(target)
    reader.model.config.save_pretrained(target)
    settings = {"parameters": reader.parameters, "trainable_parameters": sum(item.numel() for item in trainable),
                "training_sha256": file_sha256(args.training), "validation_sha256": file_sha256(args.validation),
                "source_sha256": file_sha256(args.source / "model.safetensors"), "seed": args.seed,
                "batch": args.batch, "steps": args.steps, "maximum_tokens": length,
                "learning_rate": 2e-5, "frozen_lower_layers": 3, "span_margin_weight": .35,
                "excluded_question_sha256": [file_sha256(path) for path in args.exclude_questions],
                "excluded_rows": excluded_counts,
                "provenance": capture(("training/train_open_qa_control.py", "training/train_native_qa_reader.py"))}
    write_json(args.output / "run.json", settings)
    started = perf_counter()
    best = float("inf")
    for step in range(1, args.steps + 1):
        chosen = rng.choices(positives, k=args.batch // 2) + rng.choices(negatives, k=args.batch // 2)
        rng.shuffle(chosen)
        reader.model.train()
        optimizer.zero_grad(set_to_none=True)
        loss, _, _, _ = score(reader, chosen, length)
        if not torch.isfinite(loss):
            raise FloatingPointError("control training loss became nonfinite")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable, 1.)
        scaler.step(optimizer)
        scaler.update()
        if step == 1 or step % 500 == 0 or step == args.steps:
            measured = validate(reader, validation, args.batch, length)
            status = {"step": step, "seconds": perf_counter() - started, "validation": measured,
                      "peak_cuda_bytes": torch.cuda.max_memory_allocated()}
            if measured["loss"] < best:
                if shutil.disk_usage(target).free < 10 * (1 << 30) + 170_000_000:
                    raise RuntimeError("insufficient disk for the next half-precision control checkpoint")
                from safetensors.torch import save_file

                pending = target / "model.pending"
                tensors = {key: value.detach().to(device="cpu", dtype=torch.float16).contiguous()
                           for key, value in reader.model.state_dict().items()}
                save_file(tensors, pending, metadata={"format": "pt"})
                pending.replace(target / "model.safetensors")
                best = measured["loss"]
            with (args.output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(status) + "\n")
            write_json(args.output / "status.json", {"phase": "running", **status})
            print(status, flush=True)
    write_json(args.output / "report.json", {"phase": "finished", "settings": settings,
                "seconds": perf_counter() - started, "best_sha256": file_sha256(target / "model.safetensors"),
                "best_file_bytes": (target / "model.safetensors").stat().st_size})


if __name__ == "__main__":
    main()
