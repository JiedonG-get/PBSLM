"""Independently rescore open-QA output, partitions, confidence and evidence spans."""

import argparse
from hashlib import sha256
import gzip
import json
from pathlib import Path

from evaluation.coded_risk import risk_upper
from evaluation.open_qa_metrics import calibrate, measure
from models.duplex_lm import file_sha256
from runtime.open_qa import normalized
from training.train_duplex_text import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("provide a new independent audit path")
    report = json.loads((args.run / "report.json").read_bytes())
    frozen_path = args.run / "frozen-questions.jsonl.gz"
    frozen = None
    if frozen_path.exists():
        if report["frozen_question_sha256"] != file_sha256(frozen_path):
            raise ValueError("frozen question file changed after inference setup")
        with gzip.open(frozen_path, "rt", encoding="utf-8") as stream:
            frozen = [json.loads(line) for line in stream]
    rows = []
    seen = set()
    with gzip.open(args.run / "predictions.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["id"] in seen:
                raise ValueError("open-QA output repeats a question ID")
            seen.add(row["id"])
            if report.get("calibration_question_sha256") is None:
                bucket = int.from_bytes(sha256((report["dataset"] + ":" + str(row["id"])).encode()).digest()[:4], "little") % 10
                expected = "calibration" if bucket < 4 else "test"
                if row["split"] != expected:
                    raise ValueError("question was moved between calibration and test")
            prediction = row["prediction"]
            if not 0 <= prediction["confidence"] <= 1:
                raise ValueError("invalid confidence value")
            for evidence in prediction["evidence"]:
                first, last = evidence["offset"]
                if evidence["text"][first:last] != evidence["answer"]:
                    raise ValueError("answer cannot be recovered from its claimed evidence span")
            if prediction["answer"] is not None and not any(evidence["answer"] == prediction["answer"] for evidence in prediction["evidence"]):
                raise ValueError("answer has no matching retained evidence")
            rows.append(row)
    if frozen is not None:
        observed = [{key: row[key] for key in ("id", "question", "aliases", "split")} for row in rows]
        if observed != frozen:
            raise ValueError("question identities, aliases or partitions changed during inference")
    testing = [row for row in rows if row["split"] == "test"]
    calibration = [row for row in rows if row["split"] == "calibration"]
    if {normalized(row["question"]) for row in testing} & {normalized(row["question"]) for row in calibration}:
        raise ValueError("calibration questions overlap the held-out questions")
    dataset = report["dataset"] if report.get("answer_normalization") == "dataset_standard" else None
    selected = calibrate(calibration, dataset=dataset)
    ordinary = measure(testing, dataset=dataset)
    selective = measure(testing, selected["threshold"], minimum_agreement=selected["minimum_agreement"], dataset=dataset)
    if ordinary != report["test"] or selective != report["selective_test"] or selected != report["calibration"]:
        raise ValueError("independent scoring differs from the experiment report")
    if "selective_test_error_upper_95" in report:
        upper = risk_upper(selective["errors"], selective["answered"], .05) if selective["answered"] else None
        if upper != report["selective_test_error_upper_95"]:
            raise ValueError("independent selective-risk confidence bound differs")
    result = {"verified": True, "questions": len(rows), "test": ordinary, "selective_test": selective,
              "prediction_sha256": file_sha256(args.run / "predictions.jsonl.gz"),
              "report_sha256": file_sha256(args.run / "report.json"),
              "reader_neural_parameters": report["neural_parameters"],
              "parameter_budget_passes": report["neural_parameters"] < 100000000,
              "evidence_span_integrity": True, "partition_integrity": True}
    write_json(args.output, result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
