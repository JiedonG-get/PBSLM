"""Finish a six-hour native training run with a fresh interaction and replay pass."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import sleep

from evaluation.audit_duplex_audio import audit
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


def interaction(base, tokenizer, corpus, speech, run, device, steps, *, acoustic, split_stop,
                visual_transition=False):
    status = run / "status.json"
    if status.exists() and json.loads(status.read_bytes())["phase"] == "finished":
        return
    options = []
    if acoustic is not None:
        options += ["--native-acoustic", acoustic]
    if split_stop:
        options += ["--sensory-policy", "--split-stop"]
    if visual_transition:
        options.append("--visual-transition")
    snapshots = sorted({max(1, steps // 4), max(1, steps // 2), max(1, 3 * steps // 4)})
    invoke(TRAINER, "--base", base, "--tokenizer", tokenizer, "--corpus", corpus,
           "--speech", speech, "--output", run, "--device", device, "--steps", steps,
           "--diversified", "--copy", "--copy-weight", 0.28, "--learned-thoughts",
           "--spoken-interruptions", "--triple-train", 360, "--triple-validation", 24,
           "--motion-train", 1170, "--motion-validation", 120,
           "--watch-train", 1560, "--watch-validation", 120, "--eval-every", 250,
           "--spoken-view-train", 320, "--spoken-view-validation", 24, "--paired-spoken-view",
           "--varied-briefs", "--jitter-output", "--snapshots", *snapshots, *options)


def select_interaction(runs, tokenizer, args):
    candidates = []
    for run in runs:
        terminal = json.loads((run / "status.json").read_bytes())
        if terminal["phase"] != "finished" or file_sha256(run / "checkpoint.pt") != terminal["checkpoint_sha256"]:
            raise ValueError(f"interaction checkpoint did not match terminal status for {run.name}")
        checkpoints = sorted(run.glob("interaction-step-*.pt"))
        checkpoints.append(run / "checkpoint.pt")
        for checkpoint in checkpoints:
            identity = f"{run.name}-{checkpoint.stem}"
            path = args.output / f"validation-{identity}.json"
            if not path.exists():
                invoke(TIMING, "--checkpoint", checkpoint, "--tokenizer", tokenizer, "--output", path,
                       "--speech", args.speech, "--espeak", args.espeak, "--device", args.device,
                       "--split", "validation", "--fixed-ingress", "--clips-per-command", 4)
            data = json.loads(path.read_bytes())
            if data["checkpoint_sha256"] != file_sha256(checkpoint):
                raise ValueError(f"validation recording refers to another checkpoint for {identity}")
            counts = {**data["counts"], **audit(data)["counts"]}
            stop = counts["matched_stops"] / counts["expected_stops"]
            audible = counts["matched_audible_revisions_with_correct_fact"] / counts["expected_revisions"]
            key = (counts["stale_pcm_blocks_after_ingress"] == 0,
                   min(stop, audible), stop + audible, -counts["false_stop_actions"],
                   counts["matched_stops_during_pcm"],
                   counts["arrivals_during_pcm"], counts["full_output_match"])
            candidates.append((key, checkpoint, counts))
    return max(candidates, key=lambda item: item[0]), candidates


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
    parser.add_argument("--acoustic", type=Path)
    parser.add_argument("--compare-stop-projection", action="store_true")
    parser.add_argument("--compare-visual-transition", action="store_true")
    args = parser.parse_args()
    if (args.compare_stop_projection or args.compare_visual_transition) and args.espeak is None:
        parser.error("comparing architecture variants requires eSpeak to validate audio timing")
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
        tokenizer = args.text_run / "tokenizer.json"
        runs = [run]
        interaction(args.text_run / "checkpoint.pt", tokenizer, args.corpus, args.speech,
                    run, args.device, args.interaction_steps, acoustic=args.acoustic, split_stop=False)
        if args.compare_stop_projection:
            split = args.output / "interaction-split"
            interaction(args.text_run / "checkpoint.pt", tokenizer, args.corpus, args.speech,
                        split, args.device, args.interaction_steps, acoustic=args.acoustic, split_stop=True)
            runs.append(split)
        if args.compare_visual_transition:
            visual = args.output / "interaction-visual"
            interaction(args.text_run / "checkpoint.pt", tokenizer, args.corpus, args.speech,
                        visual, args.device, args.interaction_steps, acoustic=args.acoustic,
                        split_stop=True, visual_transition=True)
            runs.append(visual)
        if args.espeak is not None:
            (_, chosen, _), candidates = select_interaction(runs, tokenizer, args)
            summary["selected_interaction"] = str(chosen.relative_to(args.output))
            summary["validation_selection"] = [
                {"checkpoint": str(candidate.relative_to(args.output)), "counts": counts}
                for _, candidate, counts in candidates
            ]
        else:
            chosen = run / "checkpoint.pt"
        native = args.output / "selected_interaction.pt"
        if not native.exists():
            native.hardlink_to(chosen)
        if file_sha256(native) != file_sha256(chosen):
            raise ValueError("best native validation checkpoint changed")
        summary["interaction_checkpoint_sha256"] = file_sha256(native)
        write_json(status_path, {"phase": "heldout_replay", **summary})
        replay = args.output / "duplex_replay.json"
        memory = args.output / "duplex_memory.json"
        if not replay.exists():
            invoke(REPLAY, "--checkpoint", native, "--tokenizer", tokenizer, "--output", replay,
                   "--diversified", "--scenes", 104, "--motion-scenes", 60, "--watch-scenes", 60,
                   "--speech", args.speech, "--spoken-interruptions", "--triple-per-command", 16,
                   "--spoken-view-per-command", 12, "--paired-spoken-view",
                   "--device", args.device,
                   "--arms", "native", "no_thought", "mask_frames", "mask_voice", "serial")
        if not memory.exists():
            invoke(MEMORY, "--checkpoint", native, "--tokenizer", tokenizer, "--output", memory)
        outputs = [replay, memory]
        if args.espeak is not None:
            timing = args.output / "duplex_live_timing.json"
            if not timing.exists():
                invoke(TIMING, "--checkpoint", native, "--tokenizer", tokenizer, "--output", timing,
                       "--speech", args.speech, "--espeak", args.espeak, "--device", args.device,
                       "--clips-per-command", 8, "--fixed-ingress")
            outputs.append(timing)
            visual_timing = args.output / "duplex_spoken_view_timing.json"
            if not visual_timing.exists():
                invoke(TIMING, "--checkpoint", native, "--tokenizer", tokenizer, "--output", visual_timing,
                       "--speech", args.speech, "--espeak", args.espeak, "--device", args.device,
                       "--clips-per-command", 8, "--fixed-ingress", "--spoken-view", "--paired-spoken-view")
            outputs.append(visual_timing)
        for path in outputs:
            data = json.loads(path.read_bytes())
            recorded = data["checkpoint"]["sha256"] if path == replay else data["checkpoint_sha256"]
            if recorded != summary["interaction_checkpoint_sha256"]:
                raise ValueError(f"checkpoint doesn't match {path.name}")
            summary[f"{path.stem}_sha256"] = file_sha256(path)
            if data["format"] == "pbslm.duplex_live_timing.v1":
                summary[f"{path.stem}_audit"] = audit(data)
        write_json(status_path, {"phase": "finished", **summary})
    except BaseException as error:
        write_json(status_path, {"phase": "failed", "error": f"{type(error).__name__}: {error}", **summary})
        raise


if __name__ == "__main__":
    main()
