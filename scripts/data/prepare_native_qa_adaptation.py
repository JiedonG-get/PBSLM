"""Align training QA evidence while preserving all reserved calibration and test questions."""

import argparse
import json
from pathlib import Path
import re

import pyarrow as pa
import pyarrow.parquet as pq

from evaluation.eval_open_qa import questions
from hashlib import sha256
from models.duplex_lm import file_sha256
from runtime.open_qa import LexicalKnowledge, normalized
from training.train_duplex_text import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--knowledge", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=20000)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("positive adaptation count is required")
    args.output.mkdir(parents=True, exist_ok=False)
    schema = pa.schema([("id", pa.string()), ("question", pa.string()), ("context", pa.string()),
                        ("answers", pa.struct([("text", pa.list_(pa.string())), ("answer_start", pa.list_(pa.int64()))])),
                        ("source", pa.string())])
    rows = []
    counts = {}
    sources = {}
    knowledge = LexicalKnowledge(args.knowledge)
    try:
        for dataset in ("nq_open", "trivia_qa"):
            train = args.root / dataset / "train-00000-of-00001.parquet"
            test = args.root / dataset / "validation-00000-of-00001.parquet"
            sources[dataset] = {"train_sha256": file_sha256(train), "test_sha256": file_sha256(test)}
            heldout = {normalized(row["question"]) for row in questions(test, dataset)}
            training = questions(train, dataset)
            development = {str(row["id"]) for row in sorted(training, key=lambda row: str(row["id"]))[:128]}
            eligible = [row for row in training if normalized(row["question"]) not in heldout
                        and str(row["id"]) not in development]
            eligible.sort(key=lambda row: sha256(("reserved-qa-calibration:" + str(row["id"])).encode()).digest())
            reserved = {str(row["id"]) for row in eligible[:8192]}
            adaptation = [row for row in training if normalized(row["question"]) not in heldout
                          and str(row["id"]) not in reserved]
            adaptation.sort(key=lambda row: sha256(("native-adaptation:" + str(row["id"])).encode()).digest())
            positives = negatives = 0
            for item in adaptation[:args.limit]:
                passages = knowledge.retrieve(item["question"], 10)
                positive = False
                negative = None
                for passage in passages:
                    match = None
                    for alias in sorted(item["aliases"], key=len, reverse=True):
                        if len(alias.strip()) < 2:
                            continue
                        found = re.search(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", passage["text"], re.IGNORECASE)
                        if found:
                            match = found
                            break
                    if match is not None and not positive:
                        rows.append({"id": str(item["id"]), "question": item["question"], "context": passage["text"],
                                     "answers": {"text": [match.group()], "answer_start": [match.start()]},
                                     "source": f"{dataset}:training:passage-{passage['id']}"})
                        positive = True
                        positives += 1
                    elif match is None and negative is None:
                        negative = passage
                if negative is not None:
                    rows.append({"id": str(item["id"]), "question": item["question"], "context": negative["text"],
                                 "answers": {"text": [], "answer_start": []},
                                 "source": f"{dataset}:training:passage-{negative['id']}"})
                    negatives += 1
            counts[dataset] = {"reserved_calibration_questions": len(reserved), "adaptation_questions": min(len(adaptation), args.limit),
                               "positive_examples": positives, "negative_examples": negatives,
                               "reserved_question_ids_sha256": sha256("\n".join(sorted(reserved)).encode()).hexdigest()}
            write_json(args.output / "status.json", {"phase": "running", "datasets": counts})
            print(counts[dataset], flush=True)
    finally:
        knowledge.close()
    path = args.output / "training.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path, compression="zstd")
    write_json(args.output / "report.json", {"phase": "finished", "datasets": counts, "source_hashes": sources,
               "knowledge_sha256": file_sha256(args.knowledge), "training_sha256": file_sha256(path),
               "examples": len(rows), "weak_supervision": "literal training-answer aliases in independently retrieved passages"})


if __name__ == "__main__":
    main()
