"""Prepare cross-dataset QA fitting data with globally disjoint question partitions."""

import argparse
from hashlib import sha256
from pathlib import Path
import re

import pyarrow as pa
import pyarrow.parquet as pq

from evaluation.open_qa_data import (DEVELOPMENT_QUESTIONS, question_texts, questions,
                                     reserve_questions, select_development)
from models.duplex_lm import file_sha256
from runtime.open_qa import LexicalKnowledge, normalized
from training.train_duplex_text import write_json


DATASETS = ("nq_open", "trivia_qa")


def rows_schema():
    return pa.schema([("id", pa.string()), ("question", pa.string()), ("context", pa.string()),
                      ("answers", pa.struct([("text", pa.list_(pa.string())),
                                              ("answer_start", pa.list_(pa.int64()))])),
                      ("source", pa.string())])


def validate_partition(fitting_rows, official_rows, development_rows, calibration_rows):
    fitted = {normalized(row["question"]) for row in fitting_rows}
    partitions = {
        "official_validation": {normalized(row["question"]) for row in official_rows},
        "development": {normalized(row["question"]) for row in development_rows},
        "calibration": {normalized(row["question"]) for row in calibration_rows},
    }
    overlap = {name: len(fitted & rows) for name, rows in partitions.items()}
    if any(overlap.values()):
        raise ValueError(f"question text leaked across fit partitions: {overlap}")
    return {"unique_fitting_questions": len(fitted), "overlap_counts": overlap,
            "fitting_questions_sha256": sha256("\n".join(sorted(fitted)).encode()).hexdigest()}


def write_questions(path, dataset, rows):
    if dataset == "nq_open":
        schema = pa.schema([("question", pa.string()), ("answer", pa.list_(pa.string()))])
        records = [{"question": row["question"], "answer": row["aliases"]} for row in rows]
    else:
        answer_type = pa.struct([("normalized_aliases", pa.list_(pa.string())),
                                 ("aliases", pa.list_(pa.string())), ("value", pa.string())])
        schema = pa.schema([("question", pa.string()), ("question_id", pa.string()), ("answer", answer_type)])
        records = [{"question": row["question"], "question_id": str(row["id"]),
                    "answer": {"normalized_aliases": row["aliases"], "aliases": row["aliases"],
                               "value": next(iter(row["aliases"]), "")}} for row in rows]
    pq.write_table(pa.Table.from_pylist(records, schema=schema), path, compression="zstd")
    return {"sha256": file_sha256(path), "questions": len(records)}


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

    training = {}
    heldout = {}
    sources = {}
    for dataset in DATASETS:
        train_path = args.root / dataset / "train-00000-of-00001.parquet"
        test_path = args.root / dataset / "validation-00000-of-00001.parquet"
        training[dataset] = questions(train_path, dataset)
        heldout[dataset] = questions(test_path, dataset)
        sources[dataset] = {"train_sha256": file_sha256(train_path),
                            "test_sha256": file_sha256(test_path)}

    squad_training_path = args.root / "squad_v2" / "train.parquet"
    squad_training_questions = question_texts(squad_training_path)
    heldout_texts = [row["question"] for rows in heldout.values() for row in rows]
    excluded_for_development = [*heldout_texts, *squad_training_questions]
    development = {}
    historical_development = [
        row for dataset in DATASETS
        for row in sorted(training[dataset], key=lambda row: str(row["id"]))[:DEVELOPMENT_QUESTIONS]
    ]
    for dataset in DATASETS:
        development[dataset] = select_development(training[dataset], excluded_for_development)
        excluded_for_development.extend(row["question"] for row in development[dataset])
    development_rows = [row for dataset in DATASETS for row in development[dataset]]
    calibration = {}
    calibration_candidates = [row for rows in heldout.values() for row in rows]
    for dataset in DATASETS:
        calibration[dataset] = reserve_questions(
            training[dataset], calibration_candidates,
            exclude_questions=squad_training_questions,
            development_questions=[*development_rows, *historical_development],
        )
        calibration_candidates.extend(calibration[dataset])
    partition_artifacts = {
        kind: {dataset: write_questions(args.output / f"{kind}-{dataset}.parquet", dataset, partitions[dataset])
               for dataset in DATASETS}
        for kind, partitions in (("development", development), ("calibration", calibration))
    }
    write_json(args.output / "partitions.json", {"phase": "finished", "artifacts": partition_artifacts})

    protected_texts = {normalized(text) for text in heldout_texts}
    protected_texts.update(normalized(row["question"]) for row in development_rows)
    protected_texts.update(normalized(row["question"]) for row in historical_development)
    protected_texts.update(normalized(row["question"])
                           for rows in calibration.values() for row in rows)

    rows = {"train": [], "validation": []}
    counts = {}
    used_questions = set()
    knowledge = LexicalKnowledge(args.knowledge)
    try:
        for dataset in DATASETS:
            candidates = [row for row in training[dataset]
                          if normalized(row["question"]) not in protected_texts]
            candidates.sort(key=lambda row: sha256(("native-adaptation:" + str(row["id"])).encode()).digest())
            positives = negatives = selected = 0
            for item in candidates:
                wording = normalized(item["question"])
                if wording in used_questions:
                    continue
                used_questions.add(wording)
                selected += 1
                membership = int.from_bytes(
                    sha256(f"adaptation-validation:{wording}".encode()).digest()[:4], "little") % 10
                split = "validation" if membership == 0 else "train"
                passages = knowledge.retrieve(item["question"], args.top_k)
                positive = False
                negative = None
                for passage in passages:
                    match = None
                    for alias in sorted(item["aliases"], key=len, reverse=True):
                        if len(alias.strip()) < 2:
                            continue
                        found = re.search(r"(?<!\w)" + re.escape(alias) + r"(?!\w)",
                                          passage["text"], re.IGNORECASE)
                        if found:
                            match = found
                            break
                    if match is not None and not positive:
                        rows[split].append({"id": str(item["id"]), "question": item["question"],
                            "context": passage["text"],
                            "answers": {"text": [match.group()], "answer_start": [match.start()]},
                            "source": f"{dataset}:training:passage-{passage['id']}"})
                        positive = True
                        positives += 1
                    elif match is None and negative is None:
                        negative = passage
                if negative is not None:
                    rows[split].append({"id": str(item["id"]), "question": item["question"],
                        "context": negative["text"], "answers": {"text": [], "answer_start": []},
                        "source": f"{dataset}:training:passage-{negative['id']}"})
                    negatives += 1
                if selected % 250 == 0:
                    print({"dataset": dataset, "questions": selected,
                           "positives": positives, "negatives": negatives}, flush=True)
                if selected == args.limit:
                    break
            if selected != args.limit:
                raise ValueError(f"only {selected} disjoint adaptation questions remain for {dataset}")
            counts[dataset] = {
                "official_validation_questions": len(heldout[dataset]),
                "development_questions": len(development[dataset]),
                "reserved_calibration_questions": len(calibration[dataset]),
                "adaptation_questions": selected,
                "positive_examples": positives,
                "negative_examples": negatives,
                "reserved_question_ids_sha256": sha256(
                    "\n".join(sorted(str(row["id"]) for row in calibration[dataset])).encode()
                ).hexdigest(),
            }
            write_json(args.output / "status.json", {"phase": "running", "datasets": counts})
            print(counts[dataset], flush=True)
    finally:
        knowledge.close()

    fitting_rows = rows["train"] + rows["validation"]
    official_rows = [row for values in heldout.values() for row in values]
    calibration_rows = [row for values in calibration.values() for row in values]
    partition_audit = validate_partition(fitting_rows, official_rows,
                                         development_rows, calibration_rows)
    artifacts = {}
    schema = rows_schema()
    for split, records in rows.items():
        path = args.output / f"{split}.parquet"
        pq.write_table(pa.Table.from_pylist(records, schema=schema), path, compression="zstd")
        artifacts[split] = {"sha256": file_sha256(path), "examples": len(records)}
    write_json(args.output / "report.json", {
        "phase": "finished", "datasets": counts, "source_hashes": sources,
        "knowledge_sha256": file_sha256(args.knowledge),
        "squad_training_questions_sha256": sha256(
            "\n".join(sorted({normalized(text) for text in squad_training_questions})).encode()
        ).hexdigest(),
        "artifacts": artifacts, "partition_artifacts": partition_artifacts,
        "partition_audit": partition_audit,
        "partition_rule": "normalized questions are disjoint across both datasets' fitting, calibration, development and official validation partitions; exact SQuAD training question matches are excluded from calibration and development",
        "weak_supervision": "literal training-answer aliases in independently retrieved passages; misses can be false negatives",
    })


if __name__ == "__main__":
    main()
