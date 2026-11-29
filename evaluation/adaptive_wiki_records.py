"""Sample reproducible language records from disjoint Wikipedia article groups."""

import argparse
from collections import defaultdict
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import zlib

import numpy as np

from evaluation.learned_storage_data import article_split
from models.file_hash import file_sha256
from training.train_duplex_text import write_json


def prepare(knowledge, counts, width, seed):
    groups = [[] for _ in counts]
    articles = [defaultdict(int) for _ in counts]
    identities = set()
    uri = knowledge.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        # Spread retrieval over the archive while keeping records from each article together.
        documents = sorted(db.execute("SELECT id, digest FROM documents"),
                           key=lambda row: sha256(f"{seed}:{row[1]}".encode()).digest())
        db.execute("CREATE TEMP TABLE lookup(document INTEGER NOT NULL, passage INTEGER NOT NULL)")
        db.execute("INSERT INTO lookup SELECT document,id FROM passages")
        db.execute("CREATE INDEX lookup_by_document ON lookup(document)")
        for identifier, digest in documents:
            fold = article_split(digest)
            if len(groups[fold]) == counts[fold]:
                continue
            texts = db.execute("SELECT p.text FROM lookup l JOIN passages p ON p.id=l.passage WHERE l.document=? ORDER BY l.passage",
                               (identifier,))
            for (blob,) in texts:
                raw = zlib.decompress(blob)
                if len(raw) < width // 2:
                    continue
                position = int.from_bytes(sha256(f"{seed}:{digest}".encode() + raw).digest()[:4], "little") % (len(raw) - width // 2 + 1)
                span = raw[position:position + width // 2]
                if span in identities:
                    continue
                identities.add(span)
                packed = np.frombuffer(span, dtype=np.uint8)
                groups[fold].append(np.column_stack((packed >> 4, packed & 15)).ravel())
                articles[fold][digest] += 1
                if len(groups[fold]) == counts[fold] or articles[fold][digest] == 24:
                    break
            if all(len(group) == count for group, count in zip(groups, counts, strict=True)):
                break
    if any(len(group) != count for group, count in zip(groups, counts, strict=True)):
        raise ValueError("insufficient disjoint Wikipedia records")
    if len(set().union(*articles)) != sum(map(len, articles)):
        raise ValueError("an article escaped the fixed partition")
    return groups, list(map(len, articles))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--knowledge", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--counts", type=int, nargs=3, default=(81920, 3072, 8192))
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--seed", type=int, default=528427)
    args = parser.parse_args()
    if args.output.suffix != ".npz" or args.output.exists() or args.width < 16 or args.width % 2 or min(args.counts) < 1:
        parser.error("provide a new .npz path, an even width and positive split counts")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    groups, articles = prepare(args.knowledge, args.counts, args.width, args.seed)
    arrays = {}
    for name, group in zip(("train", "validation", "test"), groups, strict=True):
        arrays[f"{name}_values"] = np.vstack(group)
        arrays[f"{name}_families"] = np.full(len(group), 5, dtype=np.uint8)
    np.savez_compressed(args.output, **arrays)
    write_json(args.output.with_suffix(".json"), {"sha256": file_sha256(args.output), "source_sha256": file_sha256(args.knowledge),
               "per_split_counts": args.counts, "nibbles_per_record": args.width, "article_counts": articles, "seed": args.seed,
               "wikipedia_partition": "same article hash split function as the prior learned storage suite"})


if __name__ == "__main__":
    main()
