"""Measure dense-FFN packing cost and closed-book behavior after growth."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch

from evaluation.duplex_growth_benchmark import benchmark_model
from evaluation.duplex_growth_data import evaluation_examples
from evaluation.duplex_weight_research import evaluate
from models.duplex_lm import DuplexConfig, DuplexLM, file_sha256, load_checkpoint
from models.packed_weights import PackedLinear, use_fused_cuda
from runtime.duplex_tokens import DuplexTokenizer
from training.train_duplex_text import TextBatches, write_json


FORMAT = "pbslm.duplex_packed_ffn.v1"


def pack_ffn(model, bits, *, pack=True):
    options = {"bits": bits, "group_size": 32, "tile_rows": 512}
    for block in model.blocks:
        block.up = PackedLinear(block.up, options, pack=pack)
        block.down = PackedLinear(block.down, options, pack=pack)


def restore(path, tokenizer_path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["format"] != FORMAT or payload["tokenizer_sha256"] != file_sha256(tokenizer_path):
        raise ValueError("incompatible packed PBSLM checkpoint or tokenizer")
    model = DuplexLM(DuplexConfig(**payload["config"]))
    if payload["bits"] < 32:
        pack_ffn(model, payload["bits"], pack=False)
    model.load_state_dict(payload["state_dict"], strict=True)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "corpus", "facts", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--fused", action="store_true")
    parser.add_argument("--tokens", type=int, default=64)
    args = parser.parse_args()
    if args.tokens < 1 or (args.fused and args.device != "cuda"):
        parser.error("tokens must be positive and fused projections require CUDA")
    torch.set_num_threads(2)
    device = torch.device(args.device)
    corpus = TextBatches(args.corpus)
    tokenizer = DuplexTokenizer.load(corpus.tokenizer_path)
    facts = json.loads(args.facts.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=False)
    prompts = ("At the public library, she opened the old notebook.", "清晨，她翻开桌上的笔记本。")
    results = {}
    for bits in (32, 8, 4):
        model, checkpoint = load_checkpoint(args.checkpoint, corpus.tokenizer_path)
        if not isinstance(model, DuplexLM):
            raise ValueError("expected a native duplex checkpoint")
        phase = checkpoint["progress"]["phase"]
        del checkpoint
        values = sum(block.up.weight.numel() + block.down.weight.numel() for block in model.blocks)
        if bits < 32:
            pack_ffn(model, bits)
        path = args.output / f"ffn-{bits}.pt"
        state = model.state_dict()
        torch.save({
            "format": FORMAT, "bits": bits, "config": asdict(model.config),
            "state_dict": state, "tokenizer_sha256": file_sha256(corpus.tokenizer_path),
        }, path)
        restored = restore(path, corpus.tokenizer_path)
        serialization_exact = all(torch.equal(value, restored.state_dict()[name]) for name, value in state.items())
        ffn_bytes = sum(value.nbytes for name, value in state.items()
                        if name.startswith("blocks.") and name.split(".")[2] in ("up", "down"))
        del model, state
        if args.fused:
            use_fused_cuda(restored)
        restored.to(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        timing = benchmark_model(restored, tokenizer, prompts, device, warmup=16, tokens=args.tokens)
        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        report = evaluate(restored, tokenizer, corpus, evaluation_examples(facts, phase), device, full=True)
        results[str(bits)] = {
            "ffn_values": values, "ffn_stored_bits_per_value": 8 * ffn_bytes / values,
            "checkpoint_bytes": path.stat().st_size, "checkpoint_sha256": file_sha256(path),
            "resident_tensor_bytes": sum(value.nbytes for value in restored.state_dict().values()),
            "serialized_representation_exact": serialization_exact,
            "original_fp32_values_preserved": bits == 32, "decode_peak_cuda_bytes": peak,
            "timing": timing, "evaluation": report,
        }
        del restored
    write_json(args.output / "report.json", {
        "checkpoint_sha256": file_sha256(args.checkpoint), "facts_sha256": file_sha256(args.facts),
        "corpus_manifest_sha256": corpus.digest, "phase": phase, "device": str(device),
        "fused": args.fused, "results": results,
    })


if __name__ == "__main__":
    main()
