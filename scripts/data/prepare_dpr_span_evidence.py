"""Stream training-only DPR examples into an audited, disk-bounded span corpus."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen

import pyarrow as pa
import pyarrow.parquet as pq

from evaluation.open_qa_data import DEVELOPMENT_QUESTIONS, question_texts, questions
from evaluation.provenance import capture
from models.duplex_lm import file_sha256
from runtime.open_qa import normalized
from scripts.data.prepare_native_qa_adaptation import DATASETS, rows_schema
from training.train_duplex_text import write_json


SOURCE = {
    "nq_open": ("nq", '"d1e086ace18c10a2c24fc003e188e31b-148"'),
    "trivia_qa": ("trivia", '"054d3e0964c036f253e24f2b7e77c475-118"'),
}


def objects(stream, digest):
    """Read the publishers' pretty-printed top-level JSON array."""
    if stream.readline().strip() != b"[":
        raise ValueError("expected a top-level DPR example array")
    row = bytearray()
    for line in stream:
        if not row and line.strip() == b"]":
            return
        row.extend(line)
        if len(row) > 8 * (1 << 20):
            raise ValueError("DPR row exceeded the streaming limit")
        if line.rstrip() in (b"    },", b"    }"):
            record = json.loads(row.rstrip().removesuffix(b","))
            digest.update(row)
            yield record
            row.clear()
    raise ValueError("DPR source ended before its array closed")


def select_spans(record):
    aliases = sorted({alias.strip() for alias in record["answers"] if alias.strip()}, key=lambda item: (-len(item), item))
    if not aliases:
        return None
    pattern = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, aliases)) + r")(?!\w)", re.IGNORECASE)
    positive = next(((context, match) for context in record["positive_ctxs"]
                     if (match := pattern.search(context["text"]))), None)
    negative = next((context for context in record["hard_negative_ctxs"]
                     if context["text"] and not pattern.search(context["text"])), None)
    return (*positive, negative) if positive is not None and negative is not None else None


def protected(root, partitions):
    groups = {
        "official_validation": [root / dataset / "validation-00000-of-00001.parquet" for dataset in DATASETS],
        "development": [partitions / f"development-{dataset}.parquet" for dataset in DATASETS],
        "calibration": [partitions / f"calibration-{dataset}.parquet" for dataset in DATASETS],
    }
    protected_sets = {group: {normalized(text) for path in paths for text in question_texts(path)}
                      for group, paths in groups.items()}
    prior = (sorted(questions(root / dataset / "train-00000-of-00001.parquet", dataset),
                    key=lambda item: str(item["id"]))[:DEVELOPMENT_QUESTIONS] for dataset in DATASETS)
    protected_sets["historical_development"] = {normalized(row["question"]) for rows in prior for row in rows}
    return protected_sets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--partitions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=3000, help="accepted question groups per source")
    args = parser.parse_args()
    if not 100 <= args.limit <= 20000:
        parser.error("select between 100 and 20000 question groups per source")
    protected_sets = protected(args.root, args.partitions)
    excluded = set.union(*protected_sets.values())
    args.output.mkdir(parents=True, exist_ok=False)
    seen = set()
    reports = {}
    rows = {"train": [], "validation": []}
    for dataset, (short, etag) in SOURCE.items():
        url = f"https://dl.fbaipublicfiles.com/dpr/data/retriever/biencoder-{short}-train.json.gz"
        request = Request(url, headers={"If-Match": etag})
        digest = sha256()
        counts = Counter()
        with urlopen(request, timeout=30) as response:
            if response.headers.get("ETag") != etag:
                raise ValueError(f"DPR resource identity differs for {dataset}")
            with gzip.GzipFile(fileobj=response) as stream:
                for record in objects(stream, digest):
                    counts["source_rows"] += 1
                    question = record["question"]
                    wording = normalized(question)
                    if not wording or wording in excluded or wording in seen:
                        counts["protected_or_duplicate"] += 1
                        continue
                    pair = select_spans(record)
                    if pair is None:
                        counts["no_positive_negative_pair"] += 1
                        continue
                    positive, span, negative = pair
                    identity = sha256(wording.encode()).hexdigest()
                    split = "validation" if int(identity, 16) % 10 == 0 else "train"
                    for context, answers in ((positive, {"text": [span.group()], "answer_start": [span.start()]}),
                                             (negative, {"text": [], "answer_start": []})):
                        passage_id = context.get("passage_id", context.get("psg_id"))
                        if passage_id is None:
                            raise ValueError(f"DPR training passage has no identifier for {dataset}")
                        rows[split].append({"id": identity, "question": question, "context": context["text"],
                                            "answers": answers, "source": f"dpr:{dataset}:train:{passage_id}"})
                    seen.add(wording)
                    counts[split] += 1
                    if (counts["train"] + counts["validation"]) % 250 == 0:
                        print(dataset, dict(counts), flush=True)
                    if counts["train"] + counts["validation"] == args.limit:
                        break
        if counts["train"] + counts["validation"] != args.limit:
            raise RuntimeError(f"DPR source did not produce the declared number of groups for {dataset}")
        reports[dataset] = {"url": url, "etag": etag, "consumed_json_objects_sha256": digest.hexdigest(), **counts}
    overlaps = {group: len(seen & partition) for group, partition in protected_sets.items()}
    if any(overlaps.values()):
        raise RuntimeError("DPR fitting data overlaps reserved questions")
    artifacts = {}
    for split, examples in rows.items():
        output = args.output / f"{split}.parquet"
        pq.write_table(pa.Table.from_pylist(examples, schema=rows_schema()), output, compression="zstd")
        artifacts[split] = {"bytes": output.stat().st_size, "examples": len(examples), "sha256": file_sha256(output)}
    write_json(args.output / "report.json", {
        "phase": "finished", "sources": reports, "artifacts": artifacts,
        "overlap_counts": overlaps, "parameters_added": 0,
        "selection": "DPR training arrays streamed in publisher order, one labelled matching passage and one hard negative per question",
        "limit_per_source": args.limit, "provenance": capture(("scripts/data/prepare_dpr_span_evidence.py",)),
    })


if __name__ == "__main__":
    main()
