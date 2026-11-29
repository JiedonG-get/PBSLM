"""Learn product codebooks for the frozen passage embeddings."""

import argparse
import json
from pathlib import Path
from shutil import disk_usage
from time import perf_counter

import numpy as np
import torch

from evaluation.dense_memory_index import DenseIndex
from models.file_hash import file_sha256
from training.train_duplex_text import write_json


CODES = 256


def assignments(points, centers):
    scores = 2 * (points @ centers.T) - centers.square().sum(dim=1)
    return scores.argmax(dim=1)


def train_codebook(values, generator):
    centers = values[torch.randperm(len(values), generator=generator)[:CODES]].clone()
    for _ in range(14):
        indexes = assignments(values, centers)
        counts = torch.bincount(indexes, minlength=CODES)
        means = torch.zeros_like(centers).index_add_(0, indexes, values) / counts[:, None].clamp_min(1)
        centers = torch.where((counts > 0)[:, None], means, centers)
    return centers


def source_array(path, name, metadata):
    target = path / f"{name}.npy"
    receipt = metadata["files"][name]
    if target.stat().st_size != receipt["bytes"] or file_sha256(target) != receipt["sha256"]:
        raise ValueError("dense source differs from its receipt")
    return np.load(target, mmap_mode="r")


def create(args):
    torch.set_num_threads(2)
    receipt = json.loads((args.index / "report.json").read_bytes())
    if receipt["phase"] != "finished":
        raise ValueError("source index has not completed")
    vectors = source_array(args.index, "vectors", receipt)
    ids = source_array(args.index, "ids", receipt)
    count, width = vectors.shape
    if width % args.groups or count < CODES:
        raise ValueError("equal-width codebooks require evenly divided vectors and at least 256 samples")
    args.output.mkdir(parents=True, exist_ok=False)
    if disk_usage(args.output).free < 10 * (1 << 30):
        raise RuntimeError("quantization reached the disk headroom reserve")
    started = perf_counter()
    chosen = np.random.default_rng(args.seed).choice(count, min(12288, count), replace=False)
    raw = torch.tensor(vectors[chosen], device=args.device, dtype=torch.float32)
    _, components = torch.linalg.eigh(raw.T @ raw / len(raw))
    # Interleave large and small components to balance the variance of each group.
    permutation = torch.arange(width, device=args.device).reshape(-1, args.groups).T.reshape(-1)
    rotation = components.flip(dims=(1,))[:, permutation].contiguous().half()
    training = (raw @ rotation.float()).reshape(len(raw), args.groups, -1)
    size = width // args.groups
    generator = torch.Generator().manual_seed(args.seed + 1)
    centers = torch.stack([train_codebook(training[:, block], generator) for block in range(args.groups)]).half()
    residuals = None
    if args.residual:
        innovations = []
        for block in range(args.groups):
            prior = centers[block].float()
            delta = training[:, block] - prior[assignments(training[:, block], prior)]
            innovations.append(train_codebook(delta, generator))
        residuals = torch.stack(innovations).half()
    fields = args.groups * (2 if args.residual else 1)
    codes = np.lib.format.open_memmap(args.output / "codes.npy", mode="w+", dtype=np.uint8, shape=(count, fields))
    error = 0.
    for first in range(0, count, 16384):
        values = torch.tensor(vectors[first:first + 16384].copy(), device=args.device, dtype=torch.float32)
        rotated = (values @ rotation.float()).reshape(len(values), args.groups, size)
        predicted, refinements = [], []
        for block in range(args.groups):
            code = assignments(rotated[:, block], centers[block].float())
            predicted.append(code)
            delta = rotated[:, block] - centers[block, code].float()
            if residuals is not None:
                refinement = assignments(delta, residuals[block].float())
                refinements.append(refinement)
                delta -= residuals[block, refinement].float()
            error += float(delta.square().sum())
        codes[first:first + len(values)] = torch.stack([*predicted, *refinements], dim=-1).cpu().numpy().astype(np.uint8)
        print(json.dumps({"passages": first + len(values), "total": count}), flush=True)
    codes.flush()
    np.save(args.output / "ids.npy", ids)
    np.save(args.output / "rotation.npy", rotation.cpu().numpy())
    np.save(args.output / "centers.npy", centers.cpu().numpy())
    paths = {label: args.output / f"{label}.npy" for label in ("ids", "rotation", "centers", "codes")}
    if residuals is not None:
        paths["residuals"] = args.output / "residuals.npy"
        np.save(paths["residuals"], residuals.cpu().numpy())
    write_json(args.output / "report.json", {"phase": "finished", "layout": "product_quantization",
               "knowledge_sha256": receipt["knowledge_sha256"], "encoder_sha256": receipt["encoder_sha256"],
               "source_vectors_sha256": receipt["files"]["vectors"]["sha256"], "passages": count, "width": width,
               "groups": args.groups, "centroids_per_group": CODES, "fit_vectors": len(chosen), "seed": args.seed,
               "code_bytes_per_passage": fields,
               "mean_squared_vector_error": error / count, "seconds": perf_counter() - started,
               "files": {name: {"sha256": file_sha256(path), "bytes": path.stat().st_size} for name, path in paths.items()},
               "peak_gpu_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else 0})


class QuantizedDenseIndex(DenseIndex):
    def __init__(self, path, knowledge_sha256, encoder_sha256, device="cuda"):
        self.path = path
        self.meta = json.loads((path / "report.json").read_bytes())
        if (self.meta["layout"], self.meta["phase"], self.meta["knowledge_sha256"], self.meta["encoder_sha256"]) != (
                "product_quantization", "finished", knowledge_sha256, encoder_sha256):
            raise ValueError("quantized index identity differs from corpus and encoder")
        self.ids = source_array(path, "ids", self.meta)
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        self._device = torch.device(device)
        self.codes = torch.tensor(source_array(path, "codes", self.meta), device=device)
        self.rotation = torch.tensor(source_array(path, "rotation", self.meta), dtype=self.dtype, device=device)
        self.centers = torch.tensor(source_array(path, "centers", self.meta), dtype=self.dtype, device=device)
        self.residuals = (torch.tensor(source_array(path, "residuals", self.meta), dtype=self.dtype, device=device)
                          if "residuals" in self.meta["files"] else None)

    @property
    def device(self):
        return self._device

    def block(self, offset):
        return self.decode(self.codes[offset:offset + 32768])

    def decode(self, codes):
        indexes = codes.long()
        count = self.centers.shape[0]
        groups = torch.arange(count, device=self.device)
        decoded = self.centers[groups, indexes[..., :count]]
        if self.residuals is not None:
            decoded = decoded + self.residuals[groups, indexes[..., count:]]
        return decoded.flatten(-2)

    @torch.inference_mode()
    def search(self, queries, limit=20):
        return super().search(queries.to(self.device, self.dtype) @ self.rotation, limit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--groups", type=int, default=24)
    parser.add_argument("--residual", action="store_true")
    parser.add_argument("--seed", type=int, default=852989)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.groups < 1:
        parser.error("use at least one group")
    create(args)


if __name__ == "__main__":
    main()
