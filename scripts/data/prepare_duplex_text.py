"""Verify public Parquet sources and prepare bilingual, partitioned token streams."""

import argparse
from hashlib import file_digest, sha256
from itertools import islice
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from runtime.duplex_tokens import CHINESE, END, ENGLISH, START, DuplexTokenizer


def source_rows(root, sources, language, split):
    """Read WikiText official splits and partition Chinese Wikipedia by article ID."""
    for row in sources:
        if row["language"] != language or row["role"] not in (split, "partition"):
            continue
        chinese = language == "zh"
        columns = ["id", "text"] if chinese else ["text"]
        source = pq.ParquetFile(root / row["file"])
        for batch in source.iter_batches(batch_size=1024, columns=columns):
            for entry in batch.to_pylist():
                if chinese:
                    bucket = int.from_bytes(sha256(entry["id"].encode()).digest()[:4], "big") % 100
                    partition = "test" if bucket == 0 else "validation" if bucket == 1 else "train"
                    if partition != split:
                        continue
                text = entry["text"].strip()
                for offset in range(0, len(text), 4096):
                    yield text[offset:offset + 4096]


def tokenizer_samples(root, sources, characters_per_language):
    for language in ("en", "zh"):
        rows = source_rows(root, sources, language, "train")
        count = 0
        while batch := list(islice(rows, 256)):
            yield batch
            count += sum(len(text) for text in batch)
            if count >= characters_per_language:
                break


def tokenize(root, sources, output, tokenizer, language, split, max_tokens):
    save_name = f"{language}-{split}.bin"
    path = output / save_name
    language_token = ENGLISH if language == "en" else CHINESE
    rows = source_rows(root, sources, language, split)
    count = 0
    with path.open("xb") as stream:
        while batch := list(islice(rows, 512)):
            encoded = tokenizer.encode_batch(batch)
            tokens = [token for ids in encoded for token in (START, language_token, *ids, END)]
            tokens = tokens[:max_tokens - count]
            stream.write(np.asarray(tokens, dtype="<u2").tobytes())
            count += len(tokens)
            if count == max_tokens:
                break
    if count < 1000:
        raise ValueError(f"too little text for {language} {split}")
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    return {"file": save_name, "language": language, "split": split, "tokens": count, "sha256": digest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--vocab", type=int, default=8192)
    parser.add_argument("--tokenizer-characters", type=int, default=8_000_000)
    parser.add_argument("--train-tokens", type=int, default=60_000_000)
    parser.add_argument("--eval-tokens", type=int, default=250_000)
    args = parser.parse_args()
    if not 300 <= args.vocab <= 65535 or min(args.tokenizer_characters, args.train_tokens, args.eval_tokens) < 1000:
        parser.error("positive text limits and vocabulary in 300..65535 required")

    sources = json.loads(args.sources.read_bytes())["sources"]
    for row in sources:
        path = args.sources.parent / row["file"]
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != row["sha256"]:
                raise ValueError(f"source checksum mismatch: {path}")
    args.output.mkdir(parents=True)
    tokenizer = DuplexTokenizer.train(
        tokenizer_samples(args.sources.parent, sources, args.tokenizer_characters), args.vocab,
    )
    tokenizer_path = args.output / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    print(f"Trained bilingual BPE with {tokenizer.vocab_size} tokens", flush=True)
    partitions = []
    for language in ("en", "zh"):
        for split in ("validation", "test", "train"):
            limit = args.train_tokens if split == "train" else args.eval_tokens
            entry = tokenize(args.sources.parent, sources, args.output, tokenizer, language, split, limit)
            partitions.append(entry)
            print(f"{entry['file']} {entry['tokens']:,} tokens", flush=True)
    manifest = {
        "format": "pbslm.duplex_text.v1",
        "tokenizer_sha256": sha256(tokenizer_path.read_bytes()).hexdigest(),
        "vocabulary": tokenizer.vocab_size,
        "tokenizer_characters_per_language": args.tokenizer_characters,
        "training_token_limit_per_language": args.train_tokens,
        "evaluation_token_limit_per_partition": args.eval_tokens,
        "sources": sources,
        "partitions": partitions,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
