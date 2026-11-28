"""Independently rescore matched coded-memory holdouts from two checkpoints."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from evaluation.coded_queries import FORMS
from evaluation.coded_risk import calibrate, risk_upper, score
from models.file_hash import file_sha256


def read_split(path):
    groups = {"calibration": [], "test": [], "challenge": []}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            groups[row["split"]].append(row)
    return groups


def by_template(rows, split, cutoff):
    forms = FORMS["challenge_holdout" if split == "challenge" else "evaluation"]
    prefixes = [form.split("{", 1)[0] for form in forms]
    if not all(prefixes):
        raise ValueError("every frozen form requires a nonempty literal prefix")
    counts = {form: Counter() for form in forms}
    for row in rows:
        matches = [index for index, prefix in enumerate(prefixes) if row["query"]["text"].startswith(prefix)]
        if len(matches) != 1:
            raise ValueError("the question does not match one frozen template")
        correct = row["prediction"] is not None and row["prediction"] == row["target"]
        accepted = row["prediction"] is not None and row["confidence"] >= cutoff
        counts[forms[matches[0]]].update(
            questions=1, known=row["target"] is not None, address_correct=row["address_correct"],
            raw_correct=correct, answered=accepted, correct=correct and accepted,
            errors=accepted and not correct,
        )
    return counts


def compare(best, latest, training):
    reports = {key: json.loads((path / "report.json").read_bytes())
               for key, path in (("best", best), ("latest", latest))}
    receipt = json.loads(training.read_bytes())
    if receipt["phase"] != "finished" or receipt["effective_seconds"] < 36_000:
        raise ValueError("the training receipt does not meet the effective duration")
    indexed = {}
    for role, report in reports.items():
        if report["stage"] != "held_out" or report["checkpoint_sha256"] != receipt[f"{role}_sha256"]:
            raise ValueError("holdout report is not bound to the expected checkpoint")
        indexed[role] = {row["sites"]: row for row in report["results"]}
    if indexed["best"].keys() != indexed["latest"].keys():
        raise ValueError("the two reports cover different corpus sizes")
    results = {}
    for size in sorted(indexed["best"]):
        files = {key: directory / f"predictions-{size}.jsonl"
                 for key, directory in (("best", best), ("latest", latest))}
        groups = {key: read_split(path) for key, path in files.items()}
        if indexed["best"][size]["knowledge_sha256"] != indexed["latest"][size]["knowledge_sha256"]:
            raise ValueError("the two runs used different knowledge")
        paired = {}
        for role, splits in groups.items():
            measured = indexed[role][size]
            calibration = calibrate(splits["calibration"])
            if calibration != measured["calibration"]:
                raise ValueError("independent calibration does not reproduce the report")
            cutoff = calibration["threshold"]
            checks = {"calibration_threshold": cutoff, "predictions_sha256": file_sha256(files[role])}
            for split in ("test", "challenge"):
                rows = splits[split]
                observed = score(rows, cutoff)
                if observed != measured[split]:
                    raise ValueError("independent scoring does not reproduce the report")
                answered = observed["answered"]
                checks[split] = {**observed, "error_upper_95":
                    risk_upper(observed["errors"], answered, .05) if answered else None,
                    "templates": by_template(rows, split, cutoff)}
            paired[role] = checks
        identities = sha256()
        for split in ("calibration", "test", "challenge"):
            for left, right in zip(groups["best"][split], groups["latest"][split], strict=True):
                common = left["query"], left["target"]
                if common != (right["query"], right["target"]):
                    raise ValueError("frozen questions or their targets differ")
                identities.update(json.dumps(common, ensure_ascii=False, sort_keys=True).encode() + b"\n")
        results[size] = {"question_and_target_sha256": identities.hexdigest(), **paired}
    return {"phase": "finished", "training_seconds": receipt["effective_seconds"],
            "checkpoint_steps": {key: report["reader_step"] for key, report in reports.items()},
            "source_report_sha256": {"best": file_sha256(best / "report.json"),
                                     "latest": file_sha256(latest / "report.json")},
            "training_receipt_sha256": file_sha256(training), "matched_holdouts": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("best", "latest", "training", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    result = compare(args.best, args.latest, args.training)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
