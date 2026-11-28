"""Test a separately trained address reader on fresh bilingual question forms."""

import argparse
import gzip
import json
from pathlib import Path

import torch

from evaluation.coded_risk import calibrate, risk_upper, score
from evaluation.eval_coded_memory import pool, predict, stable_world
from evaluation.provenance import capture
from models.address_reader import load_reader
from models.file_hash import file_sha256
from models.program_memory import ProgramMemory, write_memory
from training.train_duplex_text import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    checkpoint = args.checkpoint
    receipt = json.loads((checkpoint.parent / "report.json").read_bytes())
    digest = file_sha256(checkpoint)
    if receipt["phase"] != "finished" or receipt["best_sha256"] != digest:
        raise ValueError("the checkpoint must match the completed training receipt")
    reader, payload = load_reader(checkpoint)
    if reader.address_kind != "coded":
        raise ValueError("a coded address reader is required")
    args.output.mkdir(parents=True, exist_ok=False)
    size = 1_048_576
    values, regions, valid = stable_world(774831, size)
    knowledge = args.output / "knowledge.cdm"
    write_memory(knowledge, values, regions, valid, page_codec="adaptive")
    settings = {
        "calibration": (283501, "validation"), "prior_forms": (887233, "evaluation"),
        "new_forms": (414691, "challenge_followup"), "prior_challenge": (601213, "challenge_holdout"),
    }
    predictions = {}
    with ProgramMemory(knowledge) as memory:
        for role, (seed, forms) in settings.items():
            queries = pool(seed, size, regions, split=forms, count=8192)
            predictions[role], _ = predict(reader, memory, queries, batch=128)
    calibrated = calibrate(predictions["calibration"])
    threshold = calibrated["threshold"]
    results = {}
    for role, rows in predictions.items():
        result = score(rows, threshold)
        result["address_correct"] = sum(row["address_correct"] for row in rows)
        answered = result["answered"]
        result["error_upper_95"] = risk_upper(result["errors"], answered, .05) if answered else None
        results[role] = result
    path = args.output / "predictions.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for role, rows in predictions.items():
            for row in rows:
                print(json.dumps({"split": role, **row}, ensure_ascii=False), file=stream)
    write_json(args.output / "report.json", {
        "phase": "finished", "parameters": sum(parameter.numel() for parameter in reader.parameters()),
        "selected_checkpoint_step": payload["step"], "checkpoint_sha256": digest,
        "knowledge_sha256": file_sha256(knowledge), "knowledge_bytes": knowledge.stat().st_size,
        "predictions_sha256": file_sha256(path), "split_seeds_and_templates": settings,
        "calibration": calibrated, "results": results,
        "provenance": capture(("evaluation/eval_coded_language_followup.py", "evaluation/coded_queries.py",
                               "evaluation/eval_coded_memory.py", "models/address_reader.py")),
    })


if __name__ == "__main__":
    main()
