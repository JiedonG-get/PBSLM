"""Derive real question partitions without sharing a question across uses."""

from hashlib import sha256

import pyarrow.parquet as pq

from runtime.open_qa import normalized


DEVELOPMENT_QUESTIONS = 384
CALIBRATION_QUESTIONS = 8192


def questions(path, dataset):
    rows = []
    for item in pq.read_table(path, columns=["question", "answer"] + (["question_id"] if dataset == "trivia_qa" else [])).to_pylist():
        if dataset == "nq_open":
            aliases = item["answer"]
        else:
            aliases = item["answer"]["normalized_aliases"] or item["answer"]["aliases"] or [item["answer"]["value"]]
        identity = item.get("question_id", sha256(item["question"].encode()).hexdigest())
        bucket = int.from_bytes(sha256((dataset + ":" + str(identity)).encode()).digest()[:4], "little") % 10
        rows.append({"id": identity, "question": item["question"], "aliases": aliases,
                     "split": "calibration" if bucket < 4 else "test"})
    return rows


def reserve_questions(training, heldout, limit=CALIBRATION_QUESTIONS):
    development = sorted(training, key=lambda item: str(item["id"]))[:DEVELOPMENT_QUESTIONS]
    excluded = {normalized(item["question"]) for item in [*development, *heldout]}
    remaining = sorted(training, key=lambda item: sha256(("reserved-qa-calibration:" + str(item["id"])).encode()).digest())
    calibration = []
    used_ids = {str(item["id"]) for item in [*development, *heldout]}
    for item in remaining:
        text = normalized(item["question"])
        identity = str(item["id"])
        if text in excluded or identity in used_ids:
            continue
        excluded.add(text)
        used_ids.add(identity)
        calibration.append({**item, "split": "calibration"})
        if len(calibration) == limit:
            break
    if len(calibration) != limit:
        raise ValueError("too few disjoint questions for the declared calibration size")
    return calibration
