"""Run and verify the full-duplex and intrinsic-knowledge tests after pretraining."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import sleep

from evaluation.parallel_stream_campaign import alive
from models.duplex_lm import file_sha256
from training.train_duplex_text import write_json


def run(module, *args):
    subprocess.run([sys.executable, "-u", "-m", module, *map(str, args)], check=True)


def read(path):
    return json.loads(path.read_bytes())


def wait_text(pretraining, receipt):
    while True:
        status = read(pretraining / "status.json")
        if status["phase"] == "finished":
            active = status["training_seconds"] - receipt["prior_active_seconds"]
            if active < receipt["required_additional_seconds"] or receipt["required_additional_seconds"] < 36_000:
                raise RuntimeError("pretraining elapsed time is below the campaign target")
            if file_sha256(pretraining / "checkpoint.pt") != status["checkpoint_sha256"]:
                raise RuntimeError("pretraining checksum mismatch")
            return status, active
        if not alive(receipt["worker_pid"]):
            raise RuntimeError("pretraining worker stopped before reaching the target")
        sleep(30)


def campaign(args):
    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output / "status.json"
    report = {}
    if destination.is_file() and read(destination).get("phase") == "finished":
        return
    try:
        write_json(destination, {"phase": "waiting_for_pretraining"})
        receipt = read(args.receipt)
        pretrain, active = wait_text(args.pretraining, receipt)
        report.update({
            "format": "pbslm.intrinsic.campaign.v1", "additional_active_seconds": active,
            "pretraining_step": pretrain["step"], "pretraining_tokens": pretrain["train_tokens"],
            "pretraining_checkpoint_sha256": pretrain["checkpoint_sha256"],
            "starting_checkpoint_sha256": receipt["source_checkpoint_sha256"],
        })
        text_model = args.pretraining / "checkpoint.pt"
        tokenizer = args.pretraining / "tokenizer.json"
        inputs = ("--speech", args.speech, "--codec", args.codec, "--tokenizer", tokenizer)
        speech = args.output / "speech"
        write_json(destination, {"phase": "speech_training", **report})
        if not (speech / "status.json").is_file():
            run("training.train_parallel_speech", *inputs, "--base", text_model, "--scorer", args.scorer,
                "--output", speech, "--steps", args.speech_steps, "--batch", 24)
        speech_report = read(speech / "status.json")
        speech_model = speech / "checkpoint.pt"
        speech_hash = file_sha256(speech_model)
        if (speech_report["phase"] != "finished" or speech_report["checkpoint_sha256"] != speech_hash
                or speech_report["settings"]["initialization"] != report["pretraining_checkpoint_sha256"]):
            raise RuntimeError("speech checkpoint does not belong to this pretraining run")
        report["speech_checkpoint_sha256"] = speech_hash
        joint = args.output / "joint"
        write_json(destination, {"phase": "joint_training_and_deployment", **report})
        if not (joint / "status.json").is_file():
            run("training.train_intrinsic_facts", *inputs, "--base", speech_model, "--scorer", args.scorer,
                "--output", joint, "--sites", 512, "--steps", args.joint_steps, "--batch", 32,
                "--diverse-prompts", "--factorized", "--span-roles", "--eval-batch", 32,
                "--world-seed", 56189)
        measured = read(joint / "status.json")
        if measured["phase"] != "finished" or measured["base_sha256"] != speech_hash:
            raise RuntimeError("joint model does not belong to the speech checkpoint")
        report["deployment"] = {}
        for bits, weight in ((32, "model-fp32.pt"), (16, "model-fp16.pt"),
                             (8, "model-int8.pt"), (4, "model-int4.pt")):
            expected = measured["scores"][str(bits)]
            path = joint / weight
            if path.stat().st_size != expected["file_bytes"] or file_sha256(path) != expected["checkpoint_sha256"]:
                raise RuntimeError(f"invalid {bits}-bit deployment weights")
            report["deployment"][str(bits)] = expected["checkpoint_sha256"]
        write_json(destination, {"phase": "independent_playback", **report})
        for variant, checkpoint in (("speech", speech_model), ("joint", joint / "model-fp32.pt")):
            target = args.output / f"playback-{variant}"
            if not (target / "report.json").is_file():
                extra = ("--joint",) if variant == "joint" else ()
                run("evaluation.eval_duplex_playback", *inputs, "--checkpoint", checkpoint, "--output", target,
                    "--scenes", 48, "--seed", 61597, *extra)
            replay = read(target / "report.json")
            if (replay["checkpoint_sha256"] != file_sha256(checkpoint)
                    or replay["recording_sha256"] != file_sha256(target / "playback.wav")
                    or replay["scenes"] != 48 or replay["seed"] != 61597):
                raise RuntimeError("replay report does not match the campaign")
            report[f"playback_{variant}_sha256"] = file_sha256(target / "report.json")
        write_json(destination, {"phase": "finished", **report})
    except BaseException as error:
        write_json(destination, {"phase": "failed", "error": f"{type(error).__name__}: {error}", **report})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pretraining", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--speech", type=Path, required=True)
    parser.add_argument("--codec", type=Path, required=True)
    parser.add_argument("--scorer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--speech-steps", type=int, default=1800)
    parser.add_argument("--joint-steps", type=int, default=6500)
    args = parser.parse_args()
    if min(args.speech_steps, args.joint_steps) < 1:
        parser.error("training steps must be positive")
    campaign(args)


if __name__ == "__main__":
    main()
