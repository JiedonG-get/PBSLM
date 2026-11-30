"""Verify a completed dense-growth run and its final checkpoint artifacts."""

import argparse
import json
from pathlib import Path

import torch

from models.duplex_lm import file_sha256, load_checkpoint
from training.train_duplex_text import write_json


def verify(run, tokenizer_path):
    progress = json.loads((run / "progress.json").read_bytes())
    report = json.loads((run / "report.json").read_bytes())
    manifest = json.loads((run / "manifest.json").read_bytes())
    if progress["phase"] != "complete" or report["phase"] != "complete":
        raise ValueError("the training process has not published a completed run")
    if report["elapsed_seconds"] < manifest["seconds"]:
        raise ValueError("the completed run did not meet the requested duration")
    if file_sha256(run / "facts.json") != manifest["facts_sha256"]:
        raise ValueError("the fact data do not match the run manifest")
    phases = report["phases"]
    if [phase["stage"] for phase in phases] != list(range(5)):
        raise ValueError("the report does not contain all four writes and the correction stage")
    if sum(phase["steps_per_arm"] for phase in phases) != progress["steps_per_arm"]:
        raise ValueError("paired step counts do not match the final progress receipt")

    validated = {}
    for arm in ("same_width", "grown"):
        path = run / f"{arm}.pt"
        digest = file_sha256(path)
        if digest != report["artifact_sha256"][arm]:
            raise ValueError(f"{arm} checkpoint does not match the final report")
        model, checkpoint = load_checkpoint(path, tokenizer_path)
        if checkpoint["progress"] != {"phase": 4, "steps": progress["steps_per_arm"]}:
            raise ValueError(f"{arm} checkpoint has incomplete training progress")
        parameters = sum(parameter.numel() for parameter in model.parameters())
        if parameters != phases[-1]["parameters"][arm]:
            raise ValueError(f"{arm} checkpoint parameter count does not match the final report")
        if any(not parameter.isfinite().all().item() for parameter in model.parameters()):
            raise ValueError(f"{arm} checkpoint contains nonfinite parameters")
        validated[arm] = {
            "sha256": digest, "parameters": parameters,
            "ffn_width": model.blocks[0].up.out_features,
            "checkpoint_bytes": path.stat().st_size,
            "weight_bytes": sum(parameter.numel() * parameter.element_size() for parameter in model.parameters()),
        }
    return {
        "elapsed_seconds": report["elapsed_seconds"], "required_seconds": manifest["seconds"],
        "steps_per_arm": progress["steps_per_arm"], "phases": len(phases),
        "facts_sha256": manifest["facts_sha256"], "checkpoint_artifacts": validated,
        "peak_training_cuda_allocated_bytes": report["peak_cuda_allocated_bytes"],
        "disk_available_bytes_at_completion": progress["available_disk_bytes"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    write_json(args.output, verify(args.run, args.tokenizer))


if __name__ == "__main__":
    main()
