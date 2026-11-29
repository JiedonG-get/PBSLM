"""Build a four-bit semantic index with learned per-coordinate ranges."""

import argparse
import json
from pathlib import Path
from shutil import disk_usage
from time import perf_counter

import numpy as np
import torch

from evaluation.dense_memory_index import DenseIndex
from evaluation.quantize_dense_memory_index import source_array
from models.file_hash import file_sha256
from training.train_duplex_text import write_json


def compile_index(source, output, rotation_path, seed):
    receipt = json.loads((source / "report.json").read_bytes())
    if receipt["phase"] != "finished":
        raise ValueError("source index has not completed")
    vectors = source_array(source, "vectors", receipt)
    ids = source_array(source, "ids", receipt)
    count, width = vectors.shape
    output.mkdir(parents=True, exist_ok=False)
    if disk_usage(output).free < 10 * (1 << 30):
        raise RuntimeError("quantization reached the disk headroom reserve")
    started = perf_counter()
    numpy_rotation = np.load(rotation_path)
    if numpy_rotation.shape != (width, width):
        raise ValueError("rotation dimensions differ from the source index")
    rotation = torch.tensor(numpy_rotation, device="cuda", dtype=torch.float32)
    chosen = np.random.default_rng(seed).choice(count, min(16384, count), replace=False)
    subset = torch.tensor(vectors[chosen], device="cuda", dtype=torch.float32) @ rotation
    # Reliable central scales come from indexed passages alone, without questions or labels.
    scales = (torch.quantile(subset.abs(), .999, dim=0).clamp_min(1e-6) / 7).half()
    files = {name: output / f"{name}.npy" for name in ("ids", "rotation", "scales", "codes")}
    codes = np.lib.format.open_memmap(files["codes"], mode="w+", dtype=np.uint8, shape=(count, width // 2))
    error = 0.
    for first in range(0, count, 16384):
        rows = torch.tensor(vectors[first:first + 16384].copy(), device="cuda", dtype=torch.float32) @ rotation
        scaled = (rows / scales.float()).round().clamp(-7, 7)
        error += float((rows - scaled * scales.float()).square().sum())
        quantized = (scaled + 8).to(torch.uint8)
        codes[first:first + len(rows)] = ((quantized[:, ::2] << 4) | quantized[:, 1::2]).cpu().numpy()
    codes.flush()
    np.save(files["ids"], ids)
    np.save(files["rotation"], numpy_rotation)
    np.save(files["scales"], scales.cpu().numpy())
    write_json(output / "report.json", {"phase": "finished", "layout": "scalar_int4",
               "encoder_sha256": receipt["encoder_sha256"], "knowledge_sha256": receipt["knowledge_sha256"],
               "source_vectors_sha256": receipt["files"]["vectors"]["sha256"], "seed": seed, "fit_vectors": len(chosen),
               "width": width, "passages": count, "mean_squared_vector_error": error / count,
               "peak_gpu_bytes": torch.cuda.max_memory_allocated(), "seconds": perf_counter() - started,
               "files": {key: {"sha256": file_sha256(path), "bytes": path.stat().st_size} for key, path in files.items()}})


class ScalarDenseIndex(DenseIndex):
    def __init__(self, path, knowledge_sha256, encoder_sha256, device="cuda"):
        self.meta = json.loads((path / "report.json").read_bytes())
        if (self.meta["layout"], self.meta["phase"], self.meta["knowledge_sha256"], self.meta["encoder_sha256"]) != (
                "scalar_int4", "finished", knowledge_sha256, encoder_sha256):
            raise ValueError("scalar index identity differs from corpus and encoder")
        self._device = torch.device(device)
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        self.ids = source_array(path, "ids", self.meta)
        self.codes = torch.tensor(source_array(path, "codes", self.meta), device=device)
        self.rotation = torch.tensor(source_array(path, "rotation", self.meta), device=device, dtype=self.dtype)
        self.scales = torch.tensor(source_array(path, "scales", self.meta), device=device, dtype=self.dtype)

    @property
    def device(self):
        return self._device

    def block(self, offset):
        codes = self.codes[offset:offset + 32768]
        unsigned = torch.stack((codes >> 4, codes & 15), dim=-1).flatten(1).to(self.dtype)
        return (unsigned - 8) * self.scales

    @torch.inference_mode()
    def search(self, queries, limit=20):
        return super().search(queries.to(self.device, self.dtype) @ self.rotation, limit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "output", "rotation"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=95743)
    args = parser.parse_args()
    torch.set_num_threads(2)
    compile_index(args.index, args.output, args.rotation, args.seed)


if __name__ == "__main__":
    main()
