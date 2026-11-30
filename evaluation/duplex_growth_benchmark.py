"""Measure batch-one, recurrent token latency for paired growth checkpoints."""

import argparse
import gc
from pathlib import Path
from statistics import fmean
from time import perf_counter

import torch

from models.duplex_lm import file_sha256, load_checkpoint
from runtime.duplex_tokens import DuplexTokenizer, START, SPECIAL
from training.train_duplex_text import TextBatches, write_json


@torch.inference_mode()
def benchmark_model(model, tokenizer, prompts, device, *, warmup, tokens):
    model.eval()
    measurements = []
    for prompt in prompts:
        ids = torch.tensor([[START, *tokenizer.encode(prompt)]], device=device)
        hidden, state = model.encode(ids, keep_state=True)
        logits = model.logits(hidden[:, -1]).float()
        logits[:, :len(SPECIAL)] = -torch.inf
        next_token = logits.argmax(dim=-1)
        for _ in range(warmup):
            hidden, state = model.encode(next_token[:, None], state=state, keep_state=True)
            logits = model.logits(hidden[:, -1]).float()
            logits[:, :len(SPECIAL)] = -torch.inf
            next_token = logits.argmax(dim=-1)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timings = []
        for _ in range(tokens):
            started = perf_counter()
            hidden, state = model.encode(next_token[:, None], state=state, keep_state=True)
            logits = model.logits(hidden[:, -1]).float()
            logits[:, :len(SPECIAL)] = -torch.inf
            next_token = logits.argmax(dim=-1)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            timings.append(perf_counter() - started)
        measurements.extend(timings)

    ordered = sorted(measurements)
    p95_index = min(len(ordered) - 1, int(0.95 * len(ordered)))
    mean = fmean(ordered)
    return {
        "tokens": len(ordered), "mean_latency_ms": mean * 1000,
        "p50_latency_ms": ordered[len(ordered) // 2] * 1000,
        "p95_latency_ms": ordered[p95_index] * 1000,
        "tokens_per_second": 1 / mean,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--same-width", type=Path, required=True)
    parser.add_argument("--grown", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--warmup", type=int, default=32)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.warmup, args.tokens, args.repeats) < 1:
        parser.error("warmup, tokens and repeats must be positive")

    torch.set_num_threads(2)
    device = torch.device(args.device)
    corpus = TextBatches(args.corpus)
    tokenizer = DuplexTokenizer.load(corpus.tokenizer_path)
    prompts = ["At the public library, she opened the old notebook.", "清晨，她翻开桌上的笔记本。"]
    arms = {}
    for name, path in (("same_width", args.same_width), ("grown", args.grown)):
        model, checkpoint = load_checkpoint(path, corpus.tokenizer_path)
        del checkpoint
        model.to(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        repeats = [benchmark_model(model, tokenizer, prompts, device,
                                   warmup=args.warmup, tokens=args.tokens)
                   for _ in range(args.repeats)]
        arms[name] = {
            "checkpoint_sha256": file_sha256(path),
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "ffn_width": model.blocks[0].up.out_features,
            "weight_bytes": sum(parameter.numel() * parameter.element_size()
                                 for parameter in model.parameters()),
            "repeats": repeats,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device)
            if device.type == "cuda" else 0,
        }
        del model
        gc.collect()

    write_json(args.output, {
        "device": str(device), "corpus_manifest_sha256": corpus.digest,
        "prompts": prompts, "warmup_tokens_per_prompt": args.warmup,
        "measured_tokens_per_prompt": args.tokens, "repeats": args.repeats,
        "arms": arms,
    })


if __name__ == "__main__":
    main()
