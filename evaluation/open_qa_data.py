"""Derive real question partitions without sharing a question across uses."""

from hashlib import sha256
from pathlib import Path

import pyarrow.parquet as pq

from runtime.open_qa import normalized


DEVELOPMENT_QUESTIONS = 384
CALIBRATION_QUESTIONS = 8192


def select_development(training, excluded_questions, limit=DEVELOPMENT_QUESTIONS):
    """Choose unique training questions outside all declared held-out text."""
    excluded = {normalized(text) for text in excluded_questions}
    result = []
    selected = set()
    for item in sorted(training, key=lambda row: str(row["id"])):
        wording = normalized(item["question"])
        if not wording or wording in excluded or wording in selected:
            continue
        result.append(item)
        selected.add(wording)
        if len(result) == limit:
            return result
    raise ValueError("too few distinct questions remain for the development set")


def questions(path, dataset, *, merge_normalized=False):
    rows = []
    positions = {}
    identities = {}
    for item in pq.read_table(path, columns=["question", "answer"] + (["question_id"] if dataset == "trivia_qa" else [])).to_pylist():
        if dataset == "nq_open":
            aliases = item["answer"]
        else:
            aliases = item["answer"]["normalized_aliases"] or item["answer"]["aliases"] or [item["answer"]["value"]]
        identity = item.get("question_id", sha256(item["question"].encode()).hexdigest())
        wording = normalized(item["question"])
        key = ("question", wording) if merge_normalized and wording else ("identity", str(identity))
        index = positions.get(key, identities.get(str(identity)))
        if index is None:
            bucket = int.from_bytes(sha256((dataset + ":" + str(identity)).encode()).digest()[:4], "little") % 10
            rows.append({"id": identity, "question": item["question"], "aliases": list(dict.fromkeys(aliases)),
                         "split": "calibration" if bucket < 4 else "test"})
            index = len(rows) - 1
        else:
            rows[index]["aliases"] = list(dict.fromkeys([*rows[index]["aliases"], *aliases]))
        positions[key] = index
        identities[str(identity)] = index
    return rows


def question_texts(path):
    """Read questions alone for fit-source overlap exclusion."""
    result = []
    for batch in pq.ParquetFile(Path(path)).iter_batches(columns=["question"], batch_size=4096):
        result.extend(batch.column(0).to_pylist())
    return result


def reserve_questions(training, heldout, limit=CALIBRATION_QUESTIONS, *,
                      exclude_questions=(), development_questions=None):
    development = (list(development_questions) if development_questions is not None else
                   sorted(training, key=lambda item: str(item["id"]))[:DEVELOPMENT_QUESTIONS])
    excluded = {normalized(item["question"]) for item in [*development, *heldout]}
    excluded.update(normalized(text) for text in exclude_questions)
    remaining = sorted(training, key=lambda item: sha256(("reserved-qa-calibration:" + str(item["id"])).encode()).digest())
    calibration = []
    used_ids = {str(item["id"]) for item in [*development, *heldout]}
    for item in remaining:
        text = normalized(item["question"])
        identity = str(item["id"])
        if not text or text in excluded or identity in used_ids:
            continue
        excluded.add(text)
        used_ids.add(identity)
        calibration.append({**item, "split": "calibration"})
        if len(calibration) == limit:
            break
    if len(calibration) != limit:
        raise ValueError("too few disjoint questions for the declared calibration size")
    return calibration
