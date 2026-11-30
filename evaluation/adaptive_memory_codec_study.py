"""Measure file bytes, exact decoding, and free-running recall for a causal memory codec."""

import argparse
from hashlib import sha256
import json
import lzma
from pathlib import Path
import resource
from struct import Struct
from time import perf_counter
import zlib

import numpy as np
import torch

from evaluation.learned_storage_data import FAMILIES
from evaluation.learned_storage_study import pack_bits, unpack_bits
from models.adaptive_memory_codec import BOS, AdaptiveMemoryCodec
from models.file_hash import file_sha256
from models.storage_range_codec import Decoder, Encoder, cumulative
from training.train_adaptive_memory_codec import load_checkpoint
from training.train_duplex_text import write_json


HEADER = Struct("<4sII32s32s")


def export(checkpoint, destination, weight_bits):
    state = load_checkpoint(checkpoint)
    entries = {"settings": np.frombuffer(json.dumps(state["settings"]["model"], sort_keys=True).encode(), dtype=np.uint8),
               "weight_bits": np.array(weight_bits, dtype=np.uint8)}
    maximum = (1 << (weight_bits - 1)) - 1
    for label, tensor in state["model"].items():
        values = tensor.numpy()
        if values.ndim > 1:
            steps = np.maximum(np.max(np.abs(values), axis=1), 1e-8) / maximum
            quantized = np.rint(values / steps[:, None]).astype(np.int8)
            if weight_bits < 8:
                unsigned = (quantized + (1 << (weight_bits - 1))).astype(np.uint8)
                entries[label] = np.frombuffer(pack_bits(unsigned, weight_bits), dtype=np.uint8)
            else:
                entries[label] = quantized
            entries[label + ".scale"] = steps.astype("<f2")
        else:
            entries[label] = values.astype("<f2")
    np.savez_compressed(destination, **entries)
    return state


def load(path):
    with np.load(path) as entries:
        model = AdaptiveMemoryCodec(**json.loads(entries["settings"].tobytes()))
        weight_bits = int(entries["weight_bits"]) if "weight_bits" in entries else 8
        state = {}
        for label, shape in model.state_dict().items():
            values = entries[label]
            if weight_bits < 8 and shape.ndim > 1:
                unsigned = unpack_bits(values.tobytes(), weight_bits, 1, shape.numel())
                values = unsigned.astype(np.int8).reshape(tuple(shape.shape)) - (1 << (weight_bits - 1))
            values = values.astype(np.float32)
            if shape.ndim > 1:
                values *= entries[label + ".scale"].astype(np.float32)[:, None]
            state[label] = torch.as_tensor(values)
    model.load_state_dict(state)
    return model.eval()


def transfer(model, coder, count, width, values=None):
    stream = model.stream()
    previous = torch.full((count,), BOS, dtype=torch.long)
    result = np.empty((count, width), dtype=np.uint8) if values is None else values
    for index in range(width):
        cdfs = cumulative(stream.step(previous))
        if values is None:
            result[:, index] = [coder.symbol(cdf) for cdf in cdfs]
        else:
            for symbol, cdf in zip(values[:, index], cdfs, strict=True):
                coder.symbol(int(symbol), cdf)
        previous = torch.as_tensor(result[:, index].copy(), dtype=torch.long)
    return result


@torch.inference_mode()
def encode(path, weights, values):
    if values.ndim != 2 or not values.size or values.dtype != np.uint8 or values.max() >= BOS:
        raise ValueError("expected nonempty rows of nibbles")
    model = load(weights)
    coder = Encoder()
    for block in np.array_split(values, (len(values) + 127) // 128):
        transfer(model, coder, len(block), block.shape[1], block)
    header = HEADER.pack(b"PAC1", *values.shape, bytes.fromhex(file_sha256(weights)), sha256(values.tobytes()).digest())
    path.write_bytes(header + coder.finish())


@torch.inference_mode()
def decode(path, weights):
    contents = path.read_bytes()
    if len(contents) <= HEADER.size:
        raise ValueError("truncated adaptive codec archive")
    magic, count, width, model_hash, source_hash = HEADER.unpack_from(contents)
    if magic != b"PAC1" or not count or not width or bytes.fromhex(file_sha256(weights)) != model_hash:
        raise ValueError("archive header mismatch")
    if count * width > 32_000_000:
        raise ValueError("archive exceeds the decoder's value budget")
    model = load(weights)
    coder = Decoder(contents[HEADER.size:])
    result = np.concatenate([transfer(model, coder, len(group), width)
                             for group in np.array_split(np.arange(count), (count + 127) // 128)])
    if sha256(result.tobytes()).digest() != source_hash:
        raise ValueError("reconstruction checksum mismatch")
    return result


@torch.inference_mode()
def generate(model, rows, prefix_count):
    result = []
    for sample in np.array_split(rows, (len(rows) + 127) // 128):
        stream = model.stream()
        previous = torch.full((len(sample),), BOS, dtype=torch.long)
        columns = []
        for index in range(sample.shape[1]):
            logits = stream.step(previous)
            if index < prefix_count:
                previous = torch.as_tensor(sample[:, index].copy(), dtype=torch.long)
            else:
                previous = logits.argmax(dim=-1)
                columns.append(previous.numpy())
        result.append(np.column_stack(columns))
    matches = np.concatenate(result) == rows[:, prefix_count:]
    return {"values": int(matches.size), "correct": int(matches.sum()), "records": len(rows),
            "exact_records": int(matches.all(axis=1).sum()), "accuracy": float(matches.mean())}


def baseline_bytes(values):
    if values.shape[1] % 2:
        raise ValueError("expected an even number of nibbles")
    packed = (values[:, ::2] << 4) | values[:, 1::2]
    packed = packed.tobytes()
    return len(zlib.compress(packed, 9)), len(lzma.compress(packed, preset=6))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--limit-per-family", type=int)
    parser.add_argument("--weight-bits", type=int, choices=(4, 5, 6, 7, 8), default=8)
    args = parser.parse_args()
    if not args.audit and args.checkpoint is None:
        parser.error("provide a checkpoint for the initial study")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with np.load(args.data) as data:
        groups = {FAMILIES[index]: data["test_values"][data["test_families"] == index][:args.limit_per_family]
                  for index in np.unique(data["test_families"])}
    data_hash = file_sha256(args.data)
    weights = args.output / "weights.npz"
    if args.audit:
        report_path = args.output / "report.json"
        report = json.loads(report_path.read_bytes())
        if report["data_sha256"] != data_hash or report["weights_sha256"] != file_sha256(weights):
            raise ValueError("audit input files do not match the report")
        checked = {}
        for name, rows in groups.items():
            path = args.output / f"{name}.pac"
            if report["families"][name]["sha256"] != file_sha256(path) or not np.array_equal(rows, decode(path, weights)):
                raise ValueError(f"independent reconstruction failed for {name}")
            checked[name] = int(rows.size)
        write_json(args.output / "independent-audit.json", {"data_sha256": data_hash, "report_sha256": file_sha256(report_path),
                   "decoded_values": checked, "exact": True})
        return
    args.output.mkdir(parents=True, exist_ok=False)
    checkpoint = export(args.checkpoint, weights, args.weight_bits)
    runtime = load(weights)
    results = {}
    began = perf_counter()
    for name, rows in groups.items():
        path = args.output / f"{name}.pac"
        encode(path, weights, rows)
        if not np.array_equal(rows, decode(path, weights)):
            raise ValueError(f"reconstruction failed for {name}")
        zlib_bytes, lzma_bytes = baseline_bytes(rows)
        result = {"values": int(rows.size), "exact": True, "sha256": file_sha256(path), "bytes": path.stat().st_size,
                  "bits_per_value": path.stat().st_size * 8 / rows.size, "zlib_bytes": zlib_bytes, "lzma_bytes": lzma_bytes,
                  "generation": generate(runtime, rows, rows.shape[1] // 4)}
        results[name] = result
        print(json.dumps({"family": name, **result}), flush=True)
    payload = sum(result["bytes"] for result in results.values())
    values = sum(result["values"] for result in results.values())
    write_json(args.output / "report.json", {"phase": "finished", "data_sha256": data_hash,
               "checkpoint_sha256": file_sha256(args.checkpoint), "steps": checkpoint["steps"], "parameters": checkpoint["parameters"],
               "weight_bits": args.weight_bits, "weights_bytes": weights.stat().st_size,
               "weights_sha256": file_sha256(weights), "families": results,
               "bits_per_value": payload * 8 / values, "bits_per_value_with_weights": (payload + weights.stat().st_size) * 8 / values,
               "zlib_bits_per_value": sum(result["zlib_bytes"] for result in results.values()) * 8 / values,
               "lzma_bits_per_value": sum(result["lzma_bytes"] for result in results.values()) * 8 / values,
               "gpu_bytes": 0, "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
               "seconds": perf_counter() - began})


if __name__ == "__main__":
    main()
