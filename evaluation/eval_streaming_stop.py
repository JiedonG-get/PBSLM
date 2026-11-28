"""Independently replay all speaker-disjoint rolling windows with a frozen detector."""

import argparse
from pathlib import Path

import torch

from evaluation.calibrate_duplex_stop import count, evidence, streams
from evaluation.duplex_speech import DATASET_SHA256
from evaluation.provenance import capture
from models.duplex_lm import file_sha256
from models.streaming_stop import load_stop
from training.train_duplex_text import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--speech", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if file_sha256(args.speech) != DATASET_SHA256:
        parser.error("the pinned speech archive is required")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    model, checkpoint = load_stop(args.checkpoint, args.device)
    threshold = checkpoint["validation"]["threshold"]
    rows = {}
    for split, limit in (("validation", 40), ("test", 63)):
        windows, labels = streams(args.speech, split, limit)
        probabilities = evidence(model, windows, args.device)
        rows[split] = count(probabilities, labels, threshold)
        write_json(args.output / f"{split}-predictions.json", {"stop": labels.tolist(),
                                                               "probabilities": probabilities.tolist()})
    if rows["validation"] != checkpoint["validation"]:
        raise RuntimeError("frozen detector validation differs from its selection record")
    report = {"phase": "finished", "checkpoint_sha256": file_sha256(args.checkpoint),
              "checkpoint_bytes": args.checkpoint.stat().st_size, "selected_step": checkpoint["step"],
              "training": checkpoint["settings"], **rows,
              "provenance": capture(("evaluation/eval_streaming_stop.py", "evaluation/calibrate_duplex_stop.py",
                                      "models/streaming_stop.py"))}
    write_json(args.output / "report.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
