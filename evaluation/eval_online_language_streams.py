"""Evaluate causal memory on long unseen bilingual streams with paired document controls."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from evaluation.provenance import capture
from models.duplex_lm import file_sha256, load_checkpoint
from models.online_language_memory import FORMAT, LanguageMemoryState, OnlineLanguageMemory
from training.train_duplex_text import TextBatches, write_json


def summarize(values):
    result = {}
    for mode, losses in values.items():
        mean = sum(losses) / len(losses)
        result[mode] = {"nll": mean, "perplexity": math.exp(mean)}
    difference = np.asarray(values["normal"]) - np.asarray(values["off"])
    rng = np.random.default_rng(59173)
    bootstrap = np.mean(difference[rng.integers(0, len(difference), (2000, len(difference)))], axis=1)
    result["paired_document_delta"] = {"mean_nll": float(difference.mean()),
                                       "bootstrap_95": np.quantile(bootstrap, [.025, .975]).tolist()}
    return result


@torch.inference_mode()
def evaluate(model, corpus, language, args):
    values = {mode: [] for mode in ("off", "normal", "shuffled", "int8", "reset_fast", "reset_each_chunk")}
    bins = {mode: [] for mode in values}
    generator = torch.Generator().manual_seed(882191)
    partition = corpus.partitions[(language, "test")]
    spans = len(partition) // (args.length + 1)
    if args.streams > spans:
        raise ValueError("requested stream count exceeds the available nonoverlapping test spans")
    starts = torch.randperm(spans, generator=generator)[:args.streams].numpy() * (args.length + 1)
    for batch_index in range(args.streams // args.batch):
        positions = starts[batch_index * args.batch:(batch_index + 1) * args.batch]
        selected = partition[positions[:, None] + np.arange(args.length + 1)]
        tokens = torch.from_numpy(selected.astype(np.int64)).to(args.device)
        for mode in values:
            state = None
            per_token = []
            for start in range(0, args.length, args.chunk):
                segment = tokens[:, start:min(start + args.chunk, args.length)]
                target = tokens[:, start + 1:min(start + args.chunk, args.length) + 1]
                if mode == "reset_fast" and state is not None:
                    state = LanguageMemoryState(state.trunk, torch.zeros_like(state.weights), None)
                prediction, state = model(segment, None if mode == "reset_each_chunk" else state,
                                          mode="normal" if mode in ("int8", "reset_each_chunk", "reset_fast") else mode,
                                          quantized=mode == "int8")
                loss = F.cross_entropy(prediction.flatten(0, 1), target.reshape(-1), reduction="none")
                per_token.append(loss.reshape(args.batch, -1).cpu())
            losses = torch.cat(per_token, dim=1)
            values[mode].extend(losses.mean(1).tolist())
            bins[mode].append([float(part.mean()) for part in losses.chunk(4, dim=1)])
        print({"language": language, "completed_streams": (batch_index + 1) * args.batch}, flush=True)
    return {"streams": args.streams, "tokens_per_stream": args.length, "metrics": summarize(values),
            "source_spans_nonoverlapping": True, "source_offsets": starts.tolist(),
            "position_quartile_nll": {mode: np.mean(parts, axis=0).tolist() for mode, parts in bins.items()},
            "paired_document_losses": values}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--streams", type=int, default=120)
    parser.add_argument("--length", type=int, default=2048)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if min(args.streams, args.length, args.batch, args.chunk) < 1 or args.streams % args.batch:
        parser.error("positive dimensions and complete batches are required")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    corpus = TextBatches(args.corpus)
    backbone, _ = load_checkpoint(args.base, corpus.tokenizer_path)
    selected = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if selected["format"] != FORMAT or selected["settings"]["base_sha256"] != file_sha256(args.base):
        raise ValueError("language memory references a different backbone")
    width = selected["settings"]["memory_width"]
    model = OnlineLanguageMemory(backbone, key_width=width, value_width=width).to(args.device).eval()
    missing, unexpected = model.load_state_dict(selected["memory"], strict=False)
    if unexpected or any(not name.startswith("backbone.") for name in missing):
        raise ValueError("incomplete language memory weights")
    started = perf_counter()
    results = {language: evaluate(model, corpus, language, args) for language in ("en", "zh")}
    report = {"phase": "finished", "results": results, "seconds": perf_counter() - started,
              "checkpoint_sha256": file_sha256(args.checkpoint), "base_sha256": file_sha256(args.base),
              "peak_cuda_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else 0,
              "provenance": capture(("evaluation/eval_online_language_streams.py", "models/online_language_memory.py"))}
    write_json(args.output / "report.json", report)


if __name__ == "__main__":
    main()
