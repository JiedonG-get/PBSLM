"""Distill a three-layer query encoder into a fixed semantic index's vector space."""

import argparse
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path
from shutil import disk_usage
from time import perf_counter

import pyarrow.parquet as pq
import torch
from torch.nn import functional as F
from transformers import AutoModel

from evaluation.dense_memory_index import QUESTION_PREFIX, DenseEncoder
from evaluation.provenance import capture
from models.file_hash import file_sha256
from runtime.open_qa import normalized
from training.train_duplex_text import write_json


def sample(sources, exclusions, maximum):
    known = set()
    rejected = 0
    for path in exclusions:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            known.update(normalized(row["question"]) for row in map(json.loads, stream))
    available = {}
    for path in sources:
        for batch in pq.ParquetFile(path).iter_batches(columns=["question"]):
            for query in batch.column(0).to_pylist():
                key = normalized(query)
                if key in known:
                    rejected += 1
                elif key:
                    available.setdefault(key, query)
    ordering = sorted(available, key=lambda key: sha256(f"pbs-distillation:{key}".encode()).digest())
    return [available[key] for key in ordering[:maximum]], rejected


def tokenize(tokenizer, queries):
    return tokenizer([QUESTION_PREFIX + row for row in queries], max_length=72, truncation=True,
                     padding="max_length", return_tensors="pt")


def predict(model, tokens, ids):
    return F.normalize(model(**{key: value[ids] for key, value in tokens.items()}).last_hidden_state[:, 0].float(), dim=-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--source", type=Path, nargs="+", required=True)
    parser.add_argument("--exclude", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--samples", type=int, default=44000)
    args = parser.parse_args()
    if args.steps < 1 or args.samples < 1024:
        parser.error("provide a positive number of training steps and at least 1,024 queries")
    torch.set_num_threads(2)
    torch.manual_seed(815072)
    generator = torch.Generator().manual_seed(814671)
    args.output.mkdir(parents=True, exist_ok=False)
    if disk_usage(args.output).free < 10 * (1 << 30):
        raise RuntimeError("distillation reached the disk headroom reserve")
    teacher = DenseEncoder(args.teacher)
    teacher_hash = file_sha256(args.teacher / "model.safetensors")
    queries, removed = sample(args.source, args.exclude, args.samples)
    if len(queries) < 1024:
        raise ValueError("too few queries after excluding frozen questions")
    first_validation = len(queries) - 512
    tokens = tokenize(teacher.tokenizer, queries).to("cuda")
    target = torch.cat([teacher.encode(queries[first:first + 128], query=True, maximum=72).cpu()
                        for first in range(0, len(queries), 128)]).clone().cuda()
    configuration = deepcopy(teacher.model.config)
    configuration.num_hidden_layers = 3
    student = AutoModel.from_config(configuration)
    student.embeddings.load_state_dict(teacher.model.embeddings.state_dict())
    for layer, location in zip(student.encoder.layer, (0, 5, 11), strict=True):
        layer.load_state_dict(teacher.model.encoder.layer[location].state_dict())
    teacher.tokenizer.save_pretrained(args.output / "encoder")
    del teacher
    student = student.cuda()
    student.embeddings.requires_grad_(False)
    student.pooler.requires_grad_(False)
    optimizer = torch.optim.AdamW([item for item in student.parameters() if item.requires_grad], lr=.0003)
    scaler = torch.amp.GradScaler("cuda")
    validation = torch.arange(first_validation, len(queries), device="cuda")
    best = -1.
    launched = perf_counter()
    records = []
    for step in range(1, args.steps + 1):
        indices = torch.randint(first_validation, (128,), generator=generator).cuda()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            predicted = predict(student, tokens, indices)
            pairs = predicted @ target[indices].T
            relation_loss = (pairs.float() - target[indices] @ target[indices].T).square().mean()
            loss = 1 - (predicted.float() * target[indices]).sum(dim=-1).mean() + relation_loss
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.)
        scaler.step(optimizer)
        scaler.update()
        if step == 1 or step % 500 == 0 or step == args.steps:
            student.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                vectors = torch.cat([predict(student, tokens, ids) for ids in validation.split(128)])
                cosine = float((vectors * target[validation]).sum(dim=-1).mean())
            student.train()
            row = {"step": step, "validation_cosine": cosine, "batch_loss": float(loss.detach()), "seconds": perf_counter() - launched}
            print(json.dumps(row), flush=True)
            records.append(row)
            if cosine > best:
                best = cosine
                if disk_usage(args.output).free < 10 * (1 << 30):
                    raise RuntimeError("distillation reached the disk headroom reserve")
                student.save_pretrained(args.output / "encoder", state_dict={name: value.detach().cpu().half()
                                                                             for name, value in student.state_dict().items()})
    weights = args.output / "encoder" / "model.safetensors"
    write_json(args.output / "report.json", {"phase": "finished", "teacher_sha256": teacher_hash,
               "student_sha256": file_sha256(weights), "student_bytes": weights.stat().st_size, "steps": args.steps,
               "validation_cosine": best, "parameters": sum(item.numel() for item in student.parameters()),
               "training_queries": first_validation, "validation_queries": len(validation), "excluded_rows": removed,
               "source_sha256": [file_sha256(path) for path in args.source], "exclude_sha256": [file_sha256(path) for path in args.exclude],
               "records": records, "seconds": perf_counter() - launched, "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
               "provenance": capture(("training/distill_dense_queries.py", "evaluation/dense_memory_index.py"))})


if __name__ == "__main__":
    main()
