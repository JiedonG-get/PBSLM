"""Compare deployment precision during recurrent token-by-token inference."""

import argparse
from dataclasses import asdict
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F

from evaluation.provenance import capture
from models.duplex_lm import file_sha256, load_checkpoint
from models.packed_weights import pack_modules, use_fused_cuda
from models.parallel_stream import StreamConfig, StreamModel
from training.train_duplex_text import TextBatches, write_json


FORMAT = "pbslm.packed_stream.v1"
PRECISIONS = (
    ("fp16", 16, False), ("int8", 8, False), ("int8_cuda", 8, True),
    ("int4", 4, False), ("int4_cuda", 4, True),
)


def export(folder, tokenizer_path, source, name, bits, group, tile):
    model, payload = load_checkpoint(source, tokenizer_path)
    if not isinstance(model, StreamModel) or payload["stage"] != "text":
        raise ValueError("expected a PBSLM recurrent text checkpoint")
    del payload
    model.half()
    if bits < 16:
        pack_modules(model, bits=bits, group_size=group, tile_rows=tile)
    path = folder / f"{name}.pt"
    torch.save({
        "format": FORMAT, "config": asdict(model.config), "bits": bits,
        "group_size": group, "tile_rows": tile, "state": model.state_dict(),
        "tokenizer_sha256": file_sha256(tokenizer_path),
    }, path)
    return path


def restore(path, tokenizer_path, *, fused=False):
    payload = torch.load(path, weights_only=True, map_location="cpu")
    if payload["format"] != FORMAT or file_sha256(tokenizer_path) != payload["tokenizer_sha256"]:
        raise ValueError("incompatible weights or tokenizer")
    model = StreamModel(StreamConfig(**payload["config"])).half()
    if payload["bits"] < 16:
        pack_modules(model, bits=payload["bits"], group_size=payload["group_size"],
                     tile_rows=payload["tile_rows"], pack=False)
        if fused:
            use_fused_cuda(model)
    model.load_state_dict(payload["state"])
    return model


@torch.inference_mode()
def streaming_pass(model, rows):
    carry = ()
    nll = torch.zeros((), device=rows.device)
    for index in range(rows.size(1) - 1):
        logits, carry = model.language(rows[:, index:index + 1], carry)
        nll += F.cross_entropy(logits[:, 0].float(), rows[:, index + 1], reduction="sum")
    return nll, sum(tensor.nbytes for tensor in carry)


def evaluate(weights, tokenizer, rows, *, fused):
    model = restore(weights, tokenizer, fused=fused).cuda().eval()
    # Compile any kernel and initialize libraries outside the measurement.
    streaming_pass(model, rows[0][:, :4])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    latencies = []
    lower = torch.cuda.memory_allocated()
    seen, nll, carry = 0, 0., 0
    for batch in rows:
        start = perf_counter()
        part, size = streaming_pass(model, batch)
        torch.cuda.synchronize()
        latencies.append(perf_counter() - start)
        seen += batch.size(0) * (batch.size(1) - 1)
        nll += float(part)
        carry = max(carry, size)
    return {
        "file_bytes": weights.stat().st_size,
        "file_sha256": file_sha256(weights),
        "resident_tensor_bytes": sum(tensor.nbytes for tensor in model.state_dict().values()),
        "allocated_before_inference_bytes": lower,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "stream_state_bytes": carry,
        "token_nll": nll / seen,
        "tokens": seen,
        "median_batch_seconds": median(latencies),
        "seconds_per_token": sum(latencies) / seen,
        "fused": fused,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if not torch.cuda.is_available() or not 1 <= args.batch <= 8 or min(args.length, args.repeats) < 1:
        parser.error("this benchmark needs CUDA, batch in [1, 8] and positive sample dimensions")
    corpus = TextBatches(args.corpus)
    rng = torch.Generator().manual_seed(40021)
    inputs = [corpus.draws(lang, "test", length=args.length, count=args.batch, generator=rng).cuda()
              for _ in range(args.repeats) for lang in ("en", "zh")]
    args.output.mkdir(parents=True)
    checked = {"group_size": 32, "tile_rows": 512}
    results, artifacts = {}, {}
    for name, bits, fused in PRECISIONS:
        if bits not in artifacts:
            artifacts[bits] = export(args.output, corpus.tokenizer_path, args.checkpoint, name, bits,
                                     checked["group_size"], checked["tile_rows"])
        results[name] = evaluate(artifacts[bits], corpus.tokenizer_path, inputs, fused=fused)
        results[name]["bits"] = bits
        print(name, results[name], flush=True)
    report = {
        "format": FORMAT + ".benchmark", "base_sha256": file_sha256(args.checkpoint),
        "corpus_sha256": corpus.digest, "batch": args.batch, "length": args.length,
        "repeats_per_language": args.repeats, **checked, "results": results,
        "peak_scope": "peak PyTorch CUDA allocation including the model, streaming activations and fixed test rows",
        "provenance": capture(("evaluation/eval_packed_stream.py", "models/parallel_stream.py",
                               "models/packed_weights.py", "models/cuda_packed_projection.py")),
    }
    write_json(args.output / "report.json", report)


if __name__ == "__main__":
    main()
