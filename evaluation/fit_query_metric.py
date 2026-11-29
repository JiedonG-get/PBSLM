"""Estimate the metric for passage quantization from calibration fit questions."""

import argparse
from pathlib import Path

import numpy as np
import torch

from evaluation.abstract_reader_direct import partitions
from evaluation.dense_memory_index import DenseEncoder
from models.file_hash import file_sha256
from training.train_duplex_text import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, required=True, nargs="+")
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix != ".npy" or args.output.exists():
        parser.error("provide a new .npy output path")
    torch.set_num_threads(2)
    encoder = DenseEncoder(args.encoder)
    gram = torch.zeros((encoder.width, encoder.width), dtype=torch.float64)
    count = 0
    inputs = []
    for source in args.questions:
        report, audit, groups = partitions(source)
        rows = groups["fit"]
        inputs.append({"dataset": report["dataset"], "audited_prediction_sha256": audit["prediction_sha256"],
                       "fit_questions": len(rows)})
        for start in range(0, len(rows), 128):
            batch = [item["question"] for item in rows[start:start + 128]]
            vectors = encoder.encode(batch, query=True, maximum=72).cpu().double()
            gram += vectors.T @ vectors
            count += len(batch)
    np.save(args.output, (gram / count).float().numpy())
    write_json(args.output.with_suffix(".json"), {"phase": "finished", "inputs": inputs, "questions": count,
               "encoder_sha256": file_sha256(args.encoder / "model.safetensors"),
               "metric_sha256": file_sha256(args.output), "method": "uncentered second moment of the fit query vectors"})


if __name__ == "__main__":
    main()
