"""Freeze a shared suite of 64-nibble records for learned storage experiments."""

import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import zlib

import numpy as np

from models.file_hash import file_sha256


WIDTH, PREFIX, SYMBOLS = 64, 16, 16
FAMILIES = ("cycle", "reflection", "dwell", "edited", "uniform", "wikipedia")
PROGRAMS = (("fallback", 0, 0), *(('cycle', size, 0) for size in range(2, 13)),
            *(('reflection', size, 0) for size in range(2, 13)),
            *(('dwell', size, duration) for size in range(2, 5) for duration in range(2, 5)))


def addresses(program):
    name, size, duration = program
    positions = np.arange(WIDTH)
    if name == "cycle":
        return positions % size
    if name == "reflection":
        positions = positions % (2 * size)
        return np.minimum(positions, 2 * size - positions - 1)
    if name == "dwell":
        return (positions // duration % size) * duration
    raise ValueError("fallback has no fixed address program")


def simulated(rng, family, count):
    labels = np.zeros(count, np.uint8)
    values = rng.integers(SYMBOLS, size=(count, WIDTH), dtype=np.uint8)
    if family == "uniform":
        return values, labels
    choices = [i for i, program in enumerate(PROGRAMS) if program[0] == family or (family == "edited" and i)]
    for index in range(count):
        program = int(rng.choice(choices))
        values[index] = values[index, addresses(PROGRAMS[program])]
        labels[index] = program
        if family == "edited":
            changed = rng.choice(WIDTH, size=3, replace=False)
            values[index, changed] ^= rng.integers(1, SYMBOLS, size=3, dtype=np.uint8)
    return values, labels


def unique_records(rng, family, count, seen, collisions):
    retained, program_ids = [], []
    while len(retained) < count:
        values, labels = simulated(rng, family, count - len(retained))
        for row, label in zip(values, labels, strict=True):
            identity = row.tobytes()
            if identity in seen:
                collisions[family] += 1
                continue
            seen.add(identity)
            retained.append(row)
            program_ids.append(label)
    return np.asarray(retained), np.asarray(program_ids, dtype=np.uint8)


def article_split(digest):
    bucket = sha256(f"pbs-learned-storage-v1:{digest}".encode()).digest()[0]
    return 0 if bucket < 180 else 1 if bucket < 216 else 2


def wiki_records(knowledge, counts):
    data = [[] for _ in counts]
    sources = [set() for _ in counts]
    seen = set()
    uri = knowledge.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as database:
        for blob, digest in database.execute("SELECT p.text,d.digest FROM passages p JOIN documents d ON d.id=p.document ORDER BY p.id"):
            fold = article_split(digest)
            if len(data[fold]) >= counts[fold]:
                continue
            text = zlib.decompress(blob)
            if len(text) < WIDTH // 2:
                continue
            # A deterministic offset uses the full article without favoring its first line.
            span = int.from_bytes(sha256(text).digest()[:4], "little") % (len(text) - WIDTH // 2 + 1)
            raw = text[span:span + WIDTH // 2]
            if raw in seen:
                continue
            seen.add(raw)
            packed = np.frombuffer(raw, dtype=np.uint8)
            data[fold].append(np.column_stack((packed >> 4, packed & 15)).ravel())
            sources[fold].add(digest)
            if all(len(group) == cap for group, cap in zip(data, counts, strict=True)):
                break
    if any(len(group) != cap for group, cap in zip(data, counts, strict=True)):
        raise ValueError("insufficient verified Wikipedia sample")
    if sum(map(len, sources)) != len(set.union(*sources)):
        raise ValueError("Wikipedia articles crossed experiment partitions")
    return data, list(map(len, sources))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--knowledge", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--counts", type=int, nargs=3, default=(4096, 512, 1024))
    parser.add_argument("--seed", type=int, default=72105)
    args = parser.parse_args()
    if min(args.counts) < 1 or args.output.suffix != ".npz" or args.output.exists():
        parser.error("require three positive counts and a new .npz output")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    wiki, articles = wiki_records(args.knowledge, args.counts)
    private, public = {}, {}
    seen = {row.tobytes() for group in wiki for row in group}
    collisions = Counter()
    for fold, (name, count) in enumerate(zip(("train", "validation", "test"), args.counts, strict=True)):
        rng = np.random.default_rng(args.seed + fold)
        blocks = [unique_records(rng, family, count, seen, collisions) for family in FAMILIES[:-1]]
        blocks.append((np.asarray(wiki[fold]), np.zeros(count, dtype=np.uint8)))
        private[f"{name}_values"] = np.concatenate([values for values, _ in blocks])
        private[f"{name}_programs"] = np.concatenate([labels for _, labels in blocks])
        private[f"{name}_families"] = np.repeat(np.arange(len(FAMILIES), dtype=np.uint8), count)
        for key in ("values", "programs", "families"):
            public[f"{name}_{key}"] = private[f"{name}_{key}"][:-count]
    np.savez_compressed(args.output, **private)
    synthetic = args.output.with_name("synthetic.npz")
    np.savez_compressed(synthetic, **public)
    manifest = {"symbols": SYMBOLS, "record_width": WIDTH, "prefix": PREFIX, "families": FAMILIES,
                "per_family_counts": args.counts, "seed": args.seed, "wiki_source_sha256": file_sha256(args.knowledge),
                "wiki_articles_by_split": articles, "duplicates_rejected": collisions, "full_sha256": file_sha256(args.output),
                "synthetic_sha256": file_sha256(synthetic)}
    args.output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
