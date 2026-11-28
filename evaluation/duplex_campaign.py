"""Finish a six-hour native training run with a fresh interaction and replay pass."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import sleep

from models.duplex_lm import file_sha256
from training.train_duplex_text import write_json


MINIMUM_TRAINING_SECONDS = 21_600
TRAINER = "training.train_duplex_interaction"
REPLAY = "evaluation.duplex_replay"
MEMORY = "evaluation.duplex_memory_replay"
TIMING = "evaluation.duplex_live_timing"


def wait_for_text(directory, worker):
    while True:
        path = directory / "status.json"
        state = json.loads(path.read_bytes()) if path.exists() else None
        if state is not None and state["phase"] == "finished":
            if (state["training_seconds"] < MINIMUM_TRAINING_SECONDS
                    or state["requested_minimum_seconds"] < MINIMUM_TRAINING_SECONDS):
                raise ValueError("native pretraining did not reach the required six hours")
            if state["checkpoint_sha256"] != file_sha256(directory / "checkpoint.pt"):
                raise ValueError("final native text checkpoint checksum mismatch")
            return state
        if state is not None and state["phase"] != "running":
            raise RuntimeError(f"native text worker phase was {state['phase']}")
        if worker is not None:
            process = Path("/proc") / str(worker) / "stat"
            if not process.exists() or process.read_text().rsplit(") ", 1)[-1].startswith("Z "):
                raise RuntimeError("native text worker exited before logging a final checkpoint")
        sleep(30)


def invoke(module, *args):
    subprocess.run([sys.executable, "-u", "-m", module, *map(str, args)], check=True)


def interaction(base, tokenizer, corpus, speech, run, device, steps):
    status = run / "status.json"
    if status.exists() and json.loads(status.read_bytes())["phase"] == "finished":
        return
    invoke(TRAINER, "--base", base, "--tokenizer", tokenizer, "--corpus", corpus,
           "--speech", speech, "--output", run, "--device", device, "--steps", steps,
           "--diversified", "--copy", "--copy-weight", 0.28, "--learned-thoughts",
           "--spoken-interruptions", "--triple-train", 360, "--triple-validation", 24,
           "--motion-train", 1170, "--motion-validation", 120,
           "--watch-train", 1560, "--watch-validation", 120, "--eval-every", 250)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text-run", required=True, type=Path)
    parser.add_argument("--text-worker", type=int)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--speech", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--interaction-steps", type=int, default=3600)
    parser.add_argument("--espeak")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    status_path = args.output / "status.json"
    summary = {}
    try:
        write_json(status_path, {"phase": "waiting_for_native_text"})
        text = wait_for_text(args.text_run, args.text_worker)
        summary["text_training_seconds"] = text["training_seconds"]
        summary["text_training_step"] = text["step"]
        summary["text_checkpoint_sha256"] = text["checkpoint_sha256"]
        summary["text_test"] = text["test"]
        run = args.output / "interaction"
        write_json(status_path, {"phase": "native_interaction_training", **summary})
        interaction(args.text_run / "checkpoint.pt", args.text_run / "tokenizer.json",
                    args.corpus, args.speech, run, args.device, args.interaction_steps)
        native = run / "checkpoint.pt"
        metadata = json.loads((run / "status.json").read_bytes())
        if metadata["phase"] != "finished" or file_sha256(native) != metadata["checkpoint_sha256"]:
            raise ValueError("interaction checkpoint did not match terminal status")
        summary["interaction_checkpoint_sha256"] = metadata["checkpoint_sha256"]
        write_json(status_path, {"phase": "heldout_replay", **summary})
        replay = args.output / "duplex_replay.json"
        memory = args.output / "duplex_memory.json"
        tokenizer = run / "tokenizer.json"
        if not replay.exists():
            invoke(REPLAY, "--checkpoint", native, "--tokenizer", tokenizer, "--output", replay,
                   "--diversified", "--scenes", 104, "--motion-scenes", 60, "--watch-scenes", 60,
                   "--speech", args.speech, "--spoken-interruptions", "--triple-per-command", 16,
                   "--device", args.device,
                   "--arms", "native", "no_thought", "mask_frames", "mask_voice", "serial")
        if not memory.exists():
            invoke(MEMORY, "--checkpoint", native, "--tokenizer", tokenizer, "--output", memory)
        outputs = [replay, memory]
        if args.espeak is not None:
            timing = args.output / "duplex_live_timing.json"
            if not timing.exists():
                invoke(TIMING, "--checkpoint", native, "--tokenizer", tokenizer, "--output", timing,
                       "--speech", args.speech, "--espeak", args.espeak, "--device", args.device, "--clips-per-command", 8)
            outputs.append(timing)
        for path in outputs:
            data = json.loads(path.read_bytes())
            recorded = data["checkpoint"]["sha256"] if path == replay else data["checkpoint_sha256"]
            if recorded != metadata["checkpoint_sha256"]:
                raise ValueError(f"checkpoint doesn't match {path.name}")
            summary[f"{path.stem}_sha256"] = file_sha256(path)
        write_json(status_path, {"phase": "finished", **summary})
    except BaseException as error:
        write_json(status_path, {"phase": "failed", "error": f"{type(error).__name__}: {error}", **summary})
        raise


if __name__ == "__main__":
    main()
