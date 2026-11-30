"""Compile and search a small learned passage index over the sampled knowledge file."""

import argparse
from contextlib import closing
import json
from pathlib import Path
from shutil import disk_usage
import sqlite3
from time import perf_counter
import zlib

import numpy as np
import torch
from torch.nn import functional as F

from models.file_hash import file_sha256
from training.train_duplex_text import write_json


QUESTION_PREFIX = "Represent this sentence for searching relevant passages: "


class DenseEncoder:
    def __init__(self, checkpoint, device="cuda"):
        from transformers import AutoModel, AutoTokenizer

        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        self.model = AutoModel.from_pretrained(checkpoint, local_files_only=True).eval().to(device)
        if device == "cuda":
            self.model.half()
        self.parameters = sum(item.numel() for item in self.model.parameters())
        self.width = self.model.config.hidden_size

    @torch.inference_mode()
    def encode(self, texts, *, query=False, maximum=160):
        texts = [QUESTION_PREFIX + text for text in texts] if query else texts
        encoded = self.tokenizer(texts, padding=True, truncation=True, max_length=maximum,
                                 pad_to_multiple_of=8, return_tensors="pt")
        hidden = self.model(**{key: value.to(self.device) for key, value in encoded.items()}).last_hidden_state[:, 0]
        return F.normalize(hidden.float(), dim=-1)


def compile_index(args):
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output / "report.json"
    if report_path.exists():
        raise ValueError("index already completed")
    knowledge_hash = file_sha256(args.knowledge)
    model_hash = file_sha256(args.encoder / "model.safetensors")
    paths = {"ids": args.output / "ids.npy", "vectors": args.output / "vectors.npy"}
    model = DenseEncoder(args.encoder, args.device)
    uri = args.knowledge.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        (count,) = db.execute("SELECT count(*) FROM passages").fetchone()
        raw = {"ids": np.lib.format.open_memmap(paths["ids"], mode="w+", dtype="<i8", shape=(count,)),
               "vectors": np.lib.format.open_memmap(paths["vectors"], mode="w+", dtype="<f2", shape=(count, model.width))}
        offset = 0
        started = perf_counter()
        rows = db.execute("SELECT p.id,d.title,p.text FROM passages p JOIN documents d ON d.id=p.document ORDER BY p.id")
        while batch := rows.fetchmany(args.batch_size):
            stop = offset + len(batch)
            texts = [f"{title}. {zlib.decompress(blob).decode()}" for _, title, blob in batch]
            raw["vectors"][offset:stop] = model.encode(texts).cpu().numpy()
            raw["ids"][offset:stop] = [identifier for identifier, _, _ in batch]
            offset = stop
            if offset % (args.batch_size * 50) == 0:
                free = disk_usage(args.output).free
                if free < 10 * (1 << 30):
                    raise RuntimeError("index compilation reached the disk headroom reserve")
                write_json(args.output / "progress.json", {"passages": offset, "total": count, "seconds": perf_counter() - started})
                print(json.dumps({"passages": offset, "total": count, "seconds": perf_counter() - started}), flush=True)
        if offset != count:
            raise ValueError("index count differs from the frozen knowledge source")
        for item in raw.values():
            item.flush()
    write_json(report_path, {"phase": "finished", "knowledge_sha256": knowledge_hash, "encoder_sha256": model_hash,
               "passages": count, "width": model.width, "parameters": model.parameters,
               "peak_gpu_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else 0,
               "seconds": perf_counter() - started,
               "files": {name: {"sha256": file_sha256(path), "bytes": path.stat().st_size} for name, path in paths.items()}})


class DenseIndex:
    def __init__(self, path, knowledge_sha256, encoder_sha256, device="cuda", dtype=None):
        self.path = path
        self.meta = json.loads((path / "report.json").read_bytes())
        if (self.meta["phase"], self.meta["knowledge_sha256"], self.meta["encoder_sha256"]) != (
                "finished", knowledge_sha256, encoder_sha256):
            raise ValueError("dense index identity differs from the requested corpus and encoder")
        for name, entry in self.meta["files"].items():
            resource = path / f"{name}.npy"
            if resource.stat().st_size != entry["bytes"] or file_sha256(resource) != entry["sha256"]:
                raise ValueError("dense index file differs from its completed receipt")
        self.ids = np.load(path / "ids.npy", mmap_mode="r")
        self.dtype = dtype or (torch.float16 if device == "cuda" else torch.float32)
        self.vectors = torch.as_tensor(np.load(path / "vectors.npy"), device=device, dtype=self.dtype)
        if self.vectors.shape != (len(self.ids), self.meta["width"]) or not np.all(self.ids[1:] > self.ids[:-1]):
            raise ValueError("dense index has invalid vector dimensions or passage identifiers")

    @torch.inference_mode()
    def search(self, queries, limit=20):
        queries = queries.to(self.device, self.dtype)
        ceiling = min(limit, len(self.ids))
        scores = []
        ids = []
        for offset in range(0, len(self.ids), 32768):
            vectors = self.block(offset)
            local = (queries @ vectors.T).topk(min(ceiling, len(vectors)), dim=1)
            scores.append(local.values)
            ids.append(local.indices + offset)
        values = torch.cat(scores, dim=1)
        identifiers = torch.cat(ids, dim=1)
        strongest = values.topk(ceiling, dim=1)
        positions = identifiers.gather(1, strongest.indices).cpu().numpy()
        return self.ids[positions], strongest.values.float().cpu().numpy()

    @property
    def device(self):
        return self.vectors.device

    def block(self, offset):
        return self.vectors[offset:offset + 32768]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("knowledge", "encoder", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=192)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    compile_index(args)


if __name__ == "__main__":
    main()
