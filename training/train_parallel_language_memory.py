"""Train and evaluate fast-weight recall with held-out names and bilingual paraphrases."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from evaluation.parallel_language_memory import tables, trials
from evaluation.provenance import capture
from models.duplex_lm import file_sha256, load_checkpoint, save_checkpoint
from models.parallel_stream import StreamModel
from runtime.duplex_tokens import DuplexTokenizer
from runtime.parallel_stream import delta_write
from training.train_duplex_text import write_json


SOURCES = (
    "evaluation/parallel_language_memory.py", "training/train_parallel_language_memory.py",
    "runtime/parallel_stream.py", "models/parallel_stream.py",
)


def encode(model, ids, lengths):
    batch, shape = ids.shape[0], ids.shape[:2]
    tokens = ids.flatten(0, 1)
    event = model.empty + (2 * model.port_gain[0].sigmoid()) * model.tokens(tokens)
    hidden, _ = model.encode(event)
    last = hidden[torch.arange(tokens.size(0), device=tokens.device), lengths.flatten() - 1]
    key = F.normalize(model.memory_key(last).float(), dim=-1)
    return last, key.reshape(batch, shape[1], -1)


def predict(model, last, query, weights, words):
    value = (weights @ query.transpose(-1, -2)).transpose(-1, -2)
    shape = value.shape
    recall = model.memory_out(value.reshape(-1, shape[-1]).to(last.dtype))
    context = torch.cat((torch.zeros_like(last), torch.zeros_like(last), recall), dim=-1)
    hidden = model.norm(last + model.context(context))
    logits = F.linear(hidden, model.tokens.weight[words])
    return logits.reshape(*shape[:2], -1)


def examples(model, table, bindings, labels, choices):
    written, key = encode(model, table.writes[bindings], table.write_lengths[bindings])
    del written
    read = bindings * 2 + choices
    last, query = encode(model, table.queries[read], table.query_lengths[read])
    values = model.memory_value(model.tokens(labels[:, :3])).float().tanh()
    weights = values.new_zeros((len(bindings), values.size(-1), values.size(-1)))
    for index in range(3):
        weights = delta_write(weights, key[:, index], values[:, index], 1.)
    return weights, key, last, query


@torch.inference_mode()
def measure(model, table, *, seed, episodes):
    rng = torch.Generator().manual_seed(seed)
    counts = dict(saved=0, missing=0, without_memory=0, corrections=0, attributes=0, non_target_preserved=0)
    aligns = []
    for base in range(0, episodes, 24):
        size = min(24, episodes - base)
        bindings, labels, choices = trials(table, size, rng)
        weights, key, last, query = examples(model, table, bindings, labels, choices)
        answer = table.words[predict(model, last, query, weights, table.words).argmax(-1)]
        absent = table.words[predict(model, last, query, torch.zeros_like(weights), table.words).argmax(-1)]
        remaining_value = table.words[(labels[:, 0, None] == table.words).int().argmax(-1) % 4 + 1]
        value = model.memory_value(model.tokens(remaining_value)).float().tanh()
        corrected = delta_write(weights, key[:, 0], value, 1.)
        reply = table.words[predict(model, last, query, corrected, table.words).argmax(-1)]
        counts["saved"] += int((answer[:, :3] == labels[:, :3]).sum())
        counts["missing"] += int((answer[:, 3] == table.words[0]).sum())
        counts["without_memory"] += int((absent[:, :3] == labels[:, :3]).sum())
        counts["corrections"] += int((reply[:, 0] == remaining_value).sum())
        counts["non_target_preserved"] += int((reply[:, 1:3] == labels[:, 1:3]).sum())
        counts["attributes"] += int((answer[:, :2] == labels[:, :2]).all(dim=1).sum())
        aligns.append(float((key * query).sum(-1).mean()) * size)
    return {**counts, "episodes": episodes, "known_queries": 3 * episodes,
            "mean_same_binding_cosine": sum(aligns) / episodes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=5281)
    args = parser.parse_args()
    if min(args.steps, args.batch) < 1:
        parser.error("positive training length and batch are required")
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed + 1)
    tokenizer = DuplexTokenizer.load(args.tokenizer)
    model, _ = load_checkpoint(args.base, args.tokenizer)
    if not isinstance(model, StreamModel):
        parser.error("expected a recurrent checkpoint")
    if model.config.port_version == 1:
        upgraded = StreamModel(replace(model.config, port_version=2))
        weights = model.state_dict()
        gains = upgraded.port_gain.detach().clone()
        gains[:3] = weights["port_gain"]
        weights["port_gain"] = gains
        missing, unexpected = upgraded.load_state_dict(weights, strict=False)
        if set(missing) != {"voice.weight", "emit.weight", "emit.bias", "memory_value.weight"} or unexpected:
            raise ValueError("unexpected parameters in the text checkpoint")
        model = upgraded
    model.to(args.device).train()
    datasets = {split: tables(tokenizer, split).to(args.device) for split in ("train", "validation", "test")}
    train = datasets["train"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00035, fused=args.device == "cuda")
    args.output.mkdir(parents=True)
    checkpoint = args.output / "checkpoint.pt"
    source = file_sha256(args.base)
    token_sha = file_sha256(args.tokenizer)
    started = perf_counter()
    settings = {"seed": args.seed, "steps": args.steps, "base_sha256": source,
                "provenance": capture(SOURCES), "scope": "one atomic answer per episodic binding"}
    best = None
    with (args.output / "metrics.jsonl").open("x", buffering=1) as trace:
        for step in range(1, args.steps + 1):
            bindings, labels, choices = trials(train, args.batch, rng)
            weights, key, last, query = examples(model, train, bindings, labels, choices)
            with torch.autocast(args.device, dtype=torch.float16, enabled=args.device == "cuda"):
                logits = predict(model, last, query, weights, train.words)
            targets = (labels[..., None] == train.words).long().argmax(-1)
            inner = key @ query.transpose(-1, -2)
            alignment = F.mse_loss(inner, torch.eye(4, device=inner.device).expand_as(inner))
            loss = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten()) + .8 * alignment
            if not torch.isfinite(loss):
                raise FloatingPointError("invalid memory loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            if step == 1 or step % 150 == 0 or step == args.steps:
                score = measure(model, datasets["validation"], seed=66211, episodes=96)
                row = {"step": step, "seconds": perf_counter() - started, "loss": float(loss.detach()),
                       "validation": score}
                trace.write(json.dumps(row, allow_nan=False) + "\n")
                print(json.dumps(row, allow_nan=False), flush=True)
                fitness = score["saved"] + score["missing"]
                if best is None or fitness > best:
                    best = fitness
                    save_checkpoint(checkpoint, model, tokenizer_sha256=token_sha, stage="parallel-language-memory",
                                    progress=row, optimizer=optimizer, rng=rng, settings=settings)
                write_json(args.output / "status.json", {"phase": "running", **row})
    selected = torch.load(checkpoint, map_location=args.device, weights_only=True)
    model.load_state_dict(selected["state_dict"])
    test = measure(model, datasets["test"], seed=89447, episodes=192)
    result = {"phase": "finished", "selected_step": selected["progress"]["step"], "test": test,
              "checkpoint_sha256": file_sha256(checkpoint), "settings": settings,
              "seconds": perf_counter() - started}
    write_json(args.output / "status.json", result)
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
