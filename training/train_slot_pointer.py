"""Train a relation-coded span pointer from local passage and answer-offset data."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import random
from shutil import disk_usage
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
import torch

from evaluation.provenance import capture
from models.file_hash import file_sha256
from runtime.open_qa import normalized
from runtime.slot_pointer import MAX_SPAN, QUERY_LENGTH, VOCABULARY, WINDOW, SlotPointer, pointer_loss, represent, symbols, tokenize, window_starts
from training.train_duplex_text import write_json


TARGETS = 8


def gold_spans(context, pieces, annotations):
    starts = {start: index for index, (_, start, _) in enumerate(pieces)}
    ends = {end: index for index, (_, _, end) in enumerate(pieces)}
    result = set()
    for answer, begin in zip(annotations["text"], annotations["answer_start"], strict=True):
        if answer and 0 <= begin and context[begin:begin + len(answer)] == answer:
            first = starts.get(begin + len(answer) - len(answer.lstrip()))
            last = ends.get(begin + len(answer.rstrip()))
            if first is not None and last is not None and 0 <= last - first < MAX_SPAN:
                result.add((first, last - first))
    return sorted(result)


def encode_row(row):
    pieces = tokenize(row["context"])
    query, variables = symbols(row["question"])
    gold = gold_spans(row["context"], pieces, row["answers"])
    if not pieces or not query or (row["answers"]["text"] and not gold):
        return
    query = represent(query[:QUERY_LENGTH], variables)
    context = represent(pieces, variables)
    for offset in window_starts(len(context)):
        retained = [(start - offset, length) for start, length in gold if offset <= start and start + length < offset + WINDOW]
        yield query, context[offset:offset + WINDOW], retained[:TARGETS]


def bundle(rows):
    question = np.zeros((len(rows), QUERY_LENGTH, 2), dtype=np.int16)
    passage = np.zeros((len(rows), WINDOW, 2), dtype=np.int16)
    targets = np.full((len(rows), TARGETS, 2), -1, dtype=np.int16)
    for index, (q, c, g) in enumerate(rows):
        question[index, :len(q)] = q
        passage[index, :len(c)] = c
        if g:
            targets[index, :len(g)] = g
    return question, passage, targets


def excluded_questions(paths):
    excluded = set()
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            excluded.update(normalized(row["question"]) for row in map(json.loads, stream))
    return excluded


def prepare(args, settings):
    path = args.output / "tensors.npz"
    metadata = args.output / "data.json"
    if path.exists() and metadata.exists():
        report = json.loads(metadata.read_bytes())
        if report["settings"] != settings or report["sha256"] != file_sha256(path):
            raise ValueError("cached tensors differ from the registered training data")
        return path, report
    excluded = excluded_questions(args.exclude)
    groups = {"train": [], "validation": []}
    counts = Counter()
    for parquet in args.train:
        for batch in pq.ParquetFile(parquet).iter_batches(batch_size=512, columns=["question", "context", "answers"]):
            for row in batch.to_pylist():
                if normalized(row["question"]) in excluded:
                    counts.update(excluded_questions=1)
                    continue
                context_code = sha256(row["context"].encode()).digest()
                fold = "validation" if int.from_bytes(context_code[:2], "little") % 40 == 0 else "train"
                for example in encode_row(row):
                    groups[fold].append(example)
                    counts.update([fold, f"{fold}_positive" if example[2] else f"{fold}_negative"])
        print(json.dumps({"phase": "encode", "source": parquet.name, "counts": counts}), flush=True)
    random.Random(args.seed).shuffle(groups["validation"])
    if not groups["train"] or not groups["validation"]:
        raise ValueError("both document-disjoint folds must contain evidence windows")
    values = {}
    for name, source in groups.items():
        rows = source if name == "train" else source[:1024]
        q, c, g = bundle(rows)
        values.update({f"{name}_question": q, f"{name}_passage": c, f"{name}_targets": g})
    pending = path.with_suffix(".pending.npz")
    np.savez_compressed(pending, **values)
    pending.replace(path)
    report = {"settings": settings, "counts": counts, "validation_used": len(values["validation_targets"]),
              "sha256": file_sha256(path), "bytes": path.stat().st_size}
    write_json(metadata, report)
    return path, report


def save_checkpoint(path, payload):
    pending = path.with_suffix(".pending")
    torch.save(payload, pending)
    pending.replace(path)


def batch(arrays, indices, device):
    return tuple(value[indices].to(device=device, dtype=torch.long) for value in arrays)


@torch.inference_mode()
def validate(model, validation, device):
    model.eval()
    seen, exact, total_loss = 0, 0, 0.
    for indices in torch.arange(len(validation[0])).split(128):
        question, passage, labels = batch(validation, indices, device)
        logits, null = model(question, passage)
        maximum, position = logits.flatten(1).max(dim=1)
        truth = ((labels[..., 0] == position[:, None] // MAX_SPAN)
                 & (labels[..., 1] == position[:, None] % MAX_SPAN)).any(dim=1)
        has_answer = (labels[..., 0] >= 0).any(dim=1)
        exact += int(torch.where(maximum > null, truth, ~has_answer).sum())
        total_loss += float(pointer_loss(logits, null, labels)) * len(indices)
        seen += len(indices)
    model.train()
    return {"windows": seen, "exact": exact, "loss": total_loss / seen}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, nargs="+", required=True)
    parser.add_argument("--exclude", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--lexical", action="store_true")
    parser.add_argument("--seed", type=int, default=79573)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seconds", type=int, default=0)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--checkpoint-every", type=int, default=1500)
    args = parser.parse_args()
    if args.seconds < 0 or args.steps < 0 or not (args.seconds or args.steps) or min(args.batch_size, args.checkpoint_every) < 1:
        parser.error("training requires a positive time or step limit and checkpoint interval")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "report.json").exists():
        raise ValueError("training has already completed")
    if disk_usage(args.output).free < 10 * (1 << 30):
        raise RuntimeError("span training has reached the disk headroom reserve")
    torch.set_num_threads(3)
    training_settings = {"training": [file_sha256(path) for path in args.train],
                         "excluded_questions": [file_sha256(path) for path in args.exclude], "seed": args.seed,
                         "runtime_sha256": file_sha256(Path("runtime/slot_pointer.py")),
                         "training_sha256": file_sha256(Path(__file__)), "alphabet": list(VOCABULARY)}
    tensor_path, data = prepare(args, training_settings)
    with np.load(tensor_path) as tensors:
        arrays = {key: tuple(torch.from_numpy(tensors[f"{key}_{kind}"])
                             for kind in ("question", "passage", "targets")) for key in ("train", "validation")}
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed)
    model = SlotPointer(lexical=args.lexical).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.02)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    settings = {"data": data["sha256"], "lexical": args.lexical, "seed": args.seed, "parameters": parameters,
                "batch_size": args.batch_size, "device": args.device}
    latest = args.output / "latest.pt"
    best_file = args.output / "best.pt"
    steps, elapsed, best = 0, 0., float("inf")
    if latest.exists():
        previous = torch.load(latest, map_location="cpu", weights_only=True)
        if previous["settings"] != settings:
            raise ValueError("resume differs from the registered training settings")
        model.load_state_dict(previous["model"])
        optimizer.load_state_dict(previous["optimizer"])
        rng.set_state(previous["rng"])
        steps, elapsed, best = previous["steps"], previous["seconds"], previous["best_validation_loss"]
    started = perf_counter()
    while True:
        indices = torch.randint(len(arrays["train"][0]), (args.batch_size,), generator=rng)
        question, passage, labels = batch(arrays["train"], indices, device)
        optimizer.zero_grad(set_to_none=True)
        loss = pointer_loss(*model(question, passage), labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        steps += 1
        seconds = elapsed + perf_counter() - started
        done = ((args.steps > 0 and steps >= args.steps) or (args.seconds > 0 and seconds >= args.seconds))
        if steps == 1 or steps % args.checkpoint_every == 0 or done:
            result = validate(model, arrays["validation"], device)
            peak = torch.cuda.max_memory_allocated() if device.type == "cuda" else 0
            improved = result["loss"] < best
            best = min(best, result["loss"])
            payload = {"steps": steps, "seconds": seconds, "settings": settings, "model": model.state_dict(),
                       "optimizer": optimizer.state_dict(), "rng": rng.get_state(), "best_validation_loss": best}
            if improved:
                save_checkpoint(best_file, {key: payload[key] for key in ("model", "steps", "settings", "best_validation_loss")})
            save_checkpoint(latest, payload)
            row = {"steps": steps, "seconds": seconds, "validation": result, "peak_cuda_bytes": peak}
            with (args.output / "metrics.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
        if done:
            break
    write_json(args.output / "report.json", {"phase": "finished", "settings": settings, "steps": steps, "seconds": seconds,
                                            "best_sha256": file_sha256(best_file), "latest_sha256": file_sha256(latest),
                                            "data": data, "provenance": capture(("runtime/slot_pointer.py", "training/train_slot_pointer.py"))})


if __name__ == "__main__":
    main()
