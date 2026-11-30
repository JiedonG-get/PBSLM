"""Measure compressed bytes, exact decoding and free-running generation for six learned codecs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
from struct import Struct
from time import perf_counter
import zlib

import numpy as np
import torch

from evaluation.learned_storage_data import FAMILIES, PREFIX, SYMBOLS, WIDTH
from evaluation.provenance import capture
from models.file_hash import file_sha256
from models.learned_storage import METHODS, build
from models.storage_range_codec import TOTAL, Decoder, Encoder, cumulative
from training.train_duplex_text import write_json


HEADER = Struct("<4sBII32s32s")
MAGIC = b"PLS1"


def load_model(method, weights):
    with np.load(weights) as arrays:
        bank = torch.as_tensor(arrays["retrieval_bank"], dtype=torch.long) if method == "retrieval" else None
        model = build(method, bank)
        model.load_state_dict({name: torch.as_tensor(arrays[name], dtype=torch.float32)
                               for name in arrays.files if name != "retrieval_bank"})
    return model.eval()


def pack_bits(values, width):
    edges = np.arange(width - 1, -1, -1, dtype=np.uint8)
    return np.packbits((np.asarray(values, dtype=np.uint8).ravel()[:, None] >> edges) & 1).tobytes()


def unpack_bits(data, width, rows, columns):
    required = rows * columns * width
    if len(data) != (required + 7) // 8:
        raise ValueError("invalid packed side information length")
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8), count=required)
    weights = 1 << np.arange(width - 1, -1, -1)
    return (bits.reshape(-1, width) @ weights).astype(np.uint8).reshape(rows, columns)


def likelihood(method, model, size, values, side, coder):
    """Use identical causal state and symbol order for encoder and decoder."""
    decoding = isinstance(coder, Decoder)
    result = np.empty((size, WIDTH), dtype=np.uint8) if decoding else values
    encode_values = None if decoding else torch.as_tensor(values, dtype=torch.long)
    arithmetic_bits = 0.
    nll_bits = 0.
    update = None
    if method in ("ar", "ttt"):
        start, state = model.features(torch.full((size, 1), SYMBOLS, dtype=torch.long))
        current = start[:, 0]
        prefix_states = []
        first = 0
    elif method == "vq":
        inputs = torch.as_tensor(unpack_bits(side, 6, size, WIDTH // 8), dtype=torch.long)
        logits = model.decode(inputs)
        first = 0
    else:
        prefix = unpack_bits(side, 4, size, PREFIX)
        if decoding:
            result[:, :PREFIX] = prefix
        logits = model(torch.as_tensor(prefix, dtype=torch.long))
        first = PREFIX
    for column in range(first, WIDTH):
        if method in ("ar", "ttt"):
            scores = model.head(current)
            if method == "ttt" and column < PREFIX:
                prefix_states.append(current)
            if method == "ttt" and column == PREFIX:
                labels = torch.as_tensor(result[:, :PREFIX].copy(), dtype=torch.long)
                update = model.adapt(torch.stack(prefix_states, dim=1), labels)
            if update is not None:
                scores = scores + torch.bmm(current[:, None], update).squeeze(1)
        else:
            scores = logits[:, column - first]
        distributions = cumulative(scores)
        if decoding:
            result[:, column] = [coder.symbol(cdf) for cdf in distributions]
            symbol = torch.as_tensor(result[:, column].copy(), dtype=torch.long)
        else:
            symbol = encode_values[:, column]
            for value, cdf in zip(symbol.tolist(), distributions, strict=True):
                coder.symbol(value, cdf)
            identities = np.arange(size)
            bins = distributions[identities, symbol.numpy() + 1] - distributions[identities, symbol.numpy()]
            arithmetic_bits += float(np.log2(TOTAL / bins).sum())
            nll_bits -= float(scores.double().log_softmax(dim=-1)[identities, symbol].sum()) / np.log(2.)
        if method in ("ar", "ttt"):
            current, state = model.features_step(symbol, state)
    return result, arithmetic_bits, nll_bits


def encode(method, model, values, weights_hash):
    if method == "vq":
        _, indices = model.encode(torch.as_tensor(values, dtype=torch.long))
        side = pack_bits(indices.numpy(), 6)
    elif method in ("ar", "ttt"):
        side = b""
    else:
        side = pack_bits(values[:, :PREFIX], 4)
    coder = Encoder()
    _, coded_bits, nll_bits = likelihood(method, model, len(values), values, side, coder)
    header = HEADER.pack(MAGIC, METHODS.index(method), len(values), len(side),
                         bytes.fromhex(weights_hash), sha256(values.tobytes()).digest())
    return header + side + coder.finish(), len(side), coded_bits, nll_bits


def decode(path, weights):
    raw = path.read_bytes()
    if len(raw) < HEADER.size:
        raise ValueError("missing archive header")
    magic, mode, count, side_bytes, model_hash, values_hash = HEADER.unpack_from(raw)
    if magic != MAGIC or mode >= len(METHODS) or not count or HEADER.size + side_bytes >= len(raw):
        raise ValueError("invalid learned storage archive")
    if bytes.fromhex(file_sha256(weights)) != model_hash:
        raise ValueError("weights do not match the archive")
    method = METHODS[mode]
    model = load_model(method, weights)
    edge = HEADER.size + side_bytes
    result, _, _ = likelihood(method, model, count, None, raw[HEADER.size:edge], Decoder(raw[edge:]))
    if sha256(result.tobytes()).digest() != values_hash:
        raise ValueError("decoded values failed their checksum")
    return result


def free_run(model, method, values):
    prefix = torch.as_tensor(values[:, :PREFIX], dtype=torch.long)
    pred = model(prefix, update=method == "ttt") if method in ("ar", "ttt") else model(prefix)
    matches = pred.argmax(dim=-1).numpy() == values[:, PREFIX:]
    return {"values_correct": int(matches.sum()), "values": int(matches.size), "records_exact": int(matches.all(axis=1).sum()),
            "records": len(matches), "accuracy": float(matches.mean()), "whole_suffix_accuracy": float(matches.all(axis=1).mean())}


@torch.no_grad()
def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    with np.load(args.data) as suite:
        values, families = suite["test_values"], suite["test_families"]
    manifest_path = args.manifest or args.data.with_suffix(".json")
    manifest = json.loads(manifest_path.read_bytes())
    actual_hash = file_sha256(args.data)
    if actual_hash == manifest["full_sha256"]:
        tested_families = FAMILIES
    elif actual_hash == manifest["synthetic_sha256"]:
        tested_families = FAMILIES[:-1]
    else:
        raise ValueError("experiment input differs from its frozen manifest")
    if set(families.tolist()) != set(range(len(tested_families))):
        raise ValueError("the records do not match the frozen family list")
    started = perf_counter()
    methods, baselines = {}, {}
    for index, family in enumerate(tested_families):
        block = values[families == index]
        nominal = pack_bits(block, 4)
        compressed = zlib.compress(nominal, level=9)
        if not np.array_equal(unpack_bits(zlib.decompress(compressed), 4, len(block), WIDTH), block):
            raise ValueError("zlib control failed its reference reconstruction")
        baselines[family] = {"raw_bits_per_value": 4., "zlib_bits_per_value": len(compressed) * 8 / block.size}
    for method in args.methods:
        weights = args.weights / f"{'ar' if method == 'ttt' else method}.npz"
        receipt = json.loads(weights.with_name(f"{weights.stem}-training.json").read_bytes())
        digest = file_sha256(weights)
        if receipt["data_sha256"] != actual_hash or receipt["result"]["weights_sha256"] != digest:
            raise ValueError("weights differ from the frozen training receipt")
        model = load_model(method, weights)
        measured = {}
        for index, family in enumerate(tested_families):
            block = values[families == index]
            start = perf_counter()
            raw, side, estimated_bits, nll_bits = encode(method, model, block, digest)
            path = args.output / f"{method}-{family}.pls"
            path.write_bytes(raw)
            encoded_seconds = perf_counter() - start
            start = perf_counter()
            restored = decode(path, weights)
            if not np.array_equal(block, restored):
                raise ValueError("file decoder did not recover every source value")
            record = {"actual_bytes": len(raw), "archive_sha256": file_sha256(path), "side_bytes": side,
                      "bits_per_value": len(raw) * 8. / block.size, "known_values_exact": int(block.size),
                      "range_model_bits_per_value": (estimated_bits + side * 8) / block.size,
                      "nll_bits_per_value_with_side": (nll_bits + side * 8) / block.size,
                      "generation": free_run(model, method, block), "encode_seconds": encoded_seconds,
                      "decode_seconds": perf_counter() - start}
            if method == "vq":
                _, code_ids = model.encode(torch.as_tensor(block, dtype=torch.long))
                code_only = model.decode(code_ids).argmax(dim=-1).numpy() == block
                record.update(distinct_vq_codes=int(code_ids.unique().numel()), code_only_accuracy=float(code_only.mean()),
                              code_only_exact_records=int(code_only.all(axis=1).sum()))
            measured[family] = record
            print(json.dumps({"method": method, "family": family, "bpv": record["bits_per_value"],
                              "generation": record["generation"]["accuracy"]}), flush=True)
        archive_size = sum(result["actual_bytes"] for result in measured.values())
        methods[method] = {"parameters": receipt["result"]["parameters"], "weight_archive_bytes": weights.stat().st_size,
                           "weight_sha256": digest, "train_peak_cuda_bytes": receipt["result"]["train_peak_cuda_bytes"],
                           "bits_per_value": archive_size * 8 / values.size,
                           "bits_per_value_with_weights": (archive_size + weights.stat().st_size) * 8 / values.size,
                           "exact_reconstruction": True, "generation_accuracy": sum(f["generation"]["values_correct"] for f in measured.values())
                           / sum(f["generation"]["values"] for f in measured.values()), "by_family": measured}
    write_json(args.output / "report.json", {
        "phase": "finished", "data_sha256": actual_hash, "manifest": manifest, "test_values": int(values.size),
        "evaluated_families": tested_families,
        "raw_baselines": baselines, "methods": methods, "gpu_bytes": 0,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, "seconds": perf_counter() - started,
        "provenance": capture(("evaluation/learned_storage_study.py", "models/learned_storage.py", "models/storage_range_codec.py")),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args)


if __name__ == "__main__":
    main()
