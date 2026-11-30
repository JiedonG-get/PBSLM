"""Project a frozen teacher's answer-boundary distributions onto training tokens."""

import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from evaluation.provenance import capture
from models.duplex_lm import file_sha256
from runtime.duplex_tokens import DuplexTokenizer
from runtime.open_qa import ExtractiveReader
from training.train_duplex_text import write_json
from training.train_native_qa_reader import encode_alignment


def project(logits, sequences, teacher_offsets, student_offsets, context, reference, k):
    maps = ({}, {})
    for index, (first, last) in enumerate(student_offsets):
        if 0 <= first < last <= len(context):
            token = context[first:last]
            if token.strip():
                maps[0].setdefault(first + len(token) - len(token.lstrip()), index)
                maps[1][first + len(token.rstrip())] = index
    targets = np.zeros((2, k), dtype=np.int32)
    scores = np.zeros((2, k), dtype=np.float32)
    for boundary, values in enumerate(logits):
        index = maps[boundary]
        aligned = np.zeros(len(student_offsets), dtype=np.float64)
        distribution = values.softmax(dim=-1).tolist()
        aligned[0] = distribution[0]
        for probability, sequence, span in zip(distribution, sequences, teacher_offsets, strict=True):
            if sequence != 1 or span[0] == span[1]:
                continue
            first, last = span
            token = context[first:last]
            if not token.strip():
                continue
            char = first + len(token) - len(token.lstrip()) if boundary == 0 else first + len(token.rstrip())
            student_index = index.get(char)
            if student_index is not None:
                aligned[student_index] += probability
        if np.argmax(aligned) != reference[boundary]:
            return None
        chosen = np.argsort(-aligned, kind="stable")[:k]
        weights = aligned[chosen]
        if weights.sum() == 0:
            return None
        targets[boundary, :len(chosen)] = chosen
        scores[boundary, :len(chosen)] = weights / weights.sum()
    return targets, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--length", type=int, default=448)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    if args.length < 32 or args.batch < 1:
        parser.error("invalid training token length or batch size")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    teacher = ExtractiveReader(args.teacher, device="cuda")
    student_tokens = DuplexTokenizer.load(args.tokenizer)
    rows = pq.read_table(args.training, columns=["question", "context", "answers"]).to_pylist()
    k = 16
    positions = np.zeros((len(rows), 2, k), dtype=np.int32)
    probabilities = np.zeros_like(positions, dtype=np.float32)
    agreed = {"positive": 0, "negative": 0}
    for start in range(0, len(rows), args.batch):
        batch = rows[start:start + args.batch]
        prepared = [encode_alignment(student_tokens, row, args.length) for row in batch]
        inputs = teacher.tokenizer([row["question"] for row in batch], [item[1] for item in prepared],
                                   padding=True, truncation="only_second", max_length=384,
                                   return_offsets_mapping=True, return_tensors="pt")
        offsets = inputs.pop("offset_mapping").tolist()
        sequences = [inputs.sequence_ids(index) for index in range(len(batch))]
        with torch.inference_mode():
            logits = teacher.model(**{name: value.to("cuda") for name, value in inputs.items()})
            start_scores = logits.start_logits.float().cpu()
            end_scores = logits.end_logits.float().cpu()
        for local, ((_, left, right, _), context, mapping) in enumerate(prepared):
            target = project((start_scores[local], end_scores[local]), sequences[local], offsets[local],
                             mapping, context, (left, right), k)
            if target is not None and (left or not batch[local]["answers"]["text"]):
                positions[start + local], probabilities[start + local] = target
                agreed["positive" if left else "negative"] += 1
        if start % (25 * args.batch) == 0:
            print({"completed": start + len(batch), "agreed": agreed}, flush=True)
    if min(agreed.values()) == 0:
        raise RuntimeError("the teacher provided no compatible targets for one label class")
    output = args.output / "targets.npz"
    training_hash, tokenizer_hash = file_sha256(args.training), file_sha256(args.tokenizer)
    np.savez_compressed(output, positions=positions, probabilities=probabilities,
                        training_sha256=training_hash, tokenizer_sha256=tokenizer_hash,
                        maximum_tokens=args.length)
    write_json(args.output / "report.json", {
        "phase": "finished", "training_sha256": training_hash, "tokenizer_sha256": tokenizer_hash,
        "targets_sha256": file_sha256(output), "target_bytes": output.stat().st_size, "examples": len(rows),
        "agreed": agreed, "teacher_parameters": teacher.parameters,
        "teacher_sha256": file_sha256(args.teacher / "model.safetensors"),
        "student_deployment_uses_teacher": False,
        "provenance": capture(("evaluation/native_qa_teacher_targets.py", "training/train_native_qa_reader.py")),
    })


if __name__ == "__main__":
    main()
