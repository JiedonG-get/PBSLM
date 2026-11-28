"""Align training QA evidence while preserving all reserved calibration and test questions."""

import argparse
from hashlib import sha256
from pathlib import Path
import re

import pyarrow as pa
import pyarrow.parquet as pq

from evaluation.open_qa_data import questions, reserve_questions
from models.duplex_lm import file_sha256
from runtime.open_qa import LexicalKnowledge, normalized
from training.train_duplex_text import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--knowledge", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=20000)
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()
    if args.limit < 1 or args.top_k < 1:
        parser.error("positive adaptation count is required")
    args.output.mkdir(parents=True, exist_ok=False)
    schema = pa.schema([("id", pa.string()), ("question", pa.string()), ("context", pa.string()),
                        ("answers", pa.struct([("text", pa.list_(pa.string())), ("answer_start", pa.list_(pa.int64()))])),
                        ("source", pa.string())])
    rows = {"train": [], "validation": []}
    counts = {}
    sources = {}
    knowledge = LexicalKnowledge(args.knowledge)
    try:
        for dataset in ("nq_open", "trivia_qa"):
            train = args.root / dataset / "train-00000-of-00001.parquet"
            test = args.root / dataset / "validation-00000-of-00001.parquet"
            sources[dataset] = {"train_sha256": file_sha256(train), "test_sha256": file_sha256(test)}
            testing = questions(test, dataset)
            heldout = {normalized(row["question"]) for row in testing}
            training = questions(train, dataset)
            calibration = reserve_questions(training, testing)
            reserved = {str(row["id"]) for row in calibration}
            excluded = heldout | {normalized(row["question"]) for row in calibration}
            adaptation = [row for row in training if normalized(row["question"]) not in excluded and str(row["id"]) not in reserved]
            adaptation.sort(key=lambda row: sha256(("native-adaptation:" + str(row["id"])).encode()).digest())
            positives = negatives = 0
            used_questions = set()
            for item in adaptation:
                wording = normalized(item["question"])
                if wording in used_questions:
                    continue
                used_questions.add(wording)
                membership = int.from_bytes(sha256(f"adaptation-validation:{wording}".encode()).digest()[:4], "little") % 10
                split = "validation" if membership == 0 else "train"
                passages = knowledge.retrieve(item["question"], args.top_k)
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
                        rows[split].append({"id": str(item["id"]), "question": item["question"], "context": passage["text"],
                                     "answers": {"text": [match.group()], "answer_start": [match.start()]},
                                     "source": f"{dataset}:training:passage-{passage['id']}"})
                        positive = True
                        positives += 1
                    elif match is None and negative is None:
                        negative = passage
                if negative is not None:
                    rows[split].append({"id": str(item["id"]), "question": item["question"], "context": negative["text"],
                                 "answers": {"text": [], "answer_start": []},
                                 "source": f"{dataset}:training:passage-{negative['id']}"})
                    negatives += 1
                if len(used_questions) % 250 == 0:
                    print({"dataset": dataset, "questions": len(used_questions), "positives": positives, "negatives": negatives}, flush=True)
                if len(used_questions) == args.limit:
                    break
            counts[dataset] = {"reserved_calibration_questions": len(reserved), "adaptation_questions": len(used_questions),
                               "positive_examples": positives, "negative_examples": negatives,
                               "reserved_question_ids_sha256": sha256("\n".join(sorted(reserved)).encode()).hexdigest()}
            write_json(args.output / "status.json", {"phase": "running", "datasets": counts})
            print(counts[dataset], flush=True)
    finally:
        knowledge.close()
    artifacts = {}
    for split, records in rows.items():
        path = args.output / f"{split}.parquet"
        pq.write_table(pa.Table.from_pylist(records, schema=schema), path, compression="zstd")
        artifacts[split] = {"sha256": file_sha256(path), "examples": len(records)}
    write_json(args.output / "report.json", {"phase": "finished", "datasets": counts, "source_hashes": sources,
               "knowledge_sha256": file_sha256(args.knowledge), "artifacts": artifacts,
               "weak_supervision": "literal training-answer aliases in independently retrieved passages; misses can be false negatives"})


if __name__ == "__main__":
    main()
