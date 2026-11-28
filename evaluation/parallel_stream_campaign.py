"""Complete and verify the ten-hour native streaming experiment."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import sleep

from models.duplex_lm import file_sha256
from training.train_duplex_text import write_json


DURATION = 36_000


def alive(pid):
    path = Path("/proc", str(pid), "stat")
    try:
        return not path.read_text().rsplit(") ", 1)[-1].startswith("Z ")
    except FileNotFoundError:
        return False


def wait_for_pretraining(directory, worker):
    while True:
        status = directory / "status.json"
        data = json.loads(status.read_bytes()) if status.is_file() else {}
        if data.get("phase") == "finished":
            if min(data["requested_minimum_seconds"], data["training_seconds"]) < DURATION:
                raise RuntimeError("pretraining duration is below ten hours")
            if data["initialization"] != "random" or data["checkpoint_sha256"] != file_sha256(directory / "checkpoint.pt"):
                raise RuntimeError("pretraining configuration or checkpoint fails verification")
            return data
        if not alive(worker):
            raise RuntimeError(f"pretraining stopped before completing: {data}")
        sleep(30)


def run(module, *args):
    subprocess.run([sys.executable, "-u", "-m", module, *map(str, args)], check=True)


def campaign(args):
    args.output.mkdir(parents=True, exist_ok=True)
    result_path = args.output / "status.json"
    write_json(result_path, {"phase": "waiting_for_pretraining"})
    report = {}
    try:
        pretrain = wait_for_pretraining(args.pretraining, args.worker)
        report = {
            "pretraining_seconds": pretrain["training_seconds"],
            "pretraining_steps": pretrain["step"],
            "pretraining_tokens": pretrain["train_tokens"],
            "pretraining_checkpoint_sha256": pretrain["checkpoint_sha256"],
        }
        write_json(result_path, {"phase": "training_controller", **report})
        target = args.output / "joint"
        tokenizer = args.pretraining / "tokenizer.json"
        if not (target / "status.json").is_file():
            run("training.train_parallel_stream", "--base", args.pretraining / "checkpoint.pt",
                "--tokenizer", tokenizer, "--output", target, "--batch", 24, "--steps", args.joint_steps)
        controller = json.loads((target / "status.json").read_bytes())
        if controller["phase"] != "finished" or file_sha256(target / "checkpoint.pt") != controller["checkpoint_sha256"]:
            raise RuntimeError("expected a verified completed joint checkpoint")
        if controller["settings"]["initialization"] != pretrain["checkpoint_sha256"]:
            raise RuntimeError("joint checkpoint training must use the verified pretraining result")
        report["joint_checkpoint_sha256"] = controller["checkpoint_sha256"]
        write_json(result_path, {"phase": "checking_interaction", **report})
        evaluation = args.output / "runtime"
        if not (evaluation / "report.json").is_file():
            run("evaluation.eval_parallel_runtime", "--checkpoint", target / "checkpoint.pt",
                "--tokenizer", tokenizer, "--output", evaluation, "--device", "cpu")
        runtime = json.loads((evaluation / "report.json").read_bytes())
        if runtime["checkpoint_sha256"] != controller["checkpoint_sha256"]:
            raise RuntimeError("runtime report references a different checkpoint")
        report["runtime_report_sha256"] = file_sha256(evaluation / "report.json")
        write_json(result_path, {"phase": "finished", **report})
    except BaseException as error:
        write_json(result_path, {"phase": "failed", "error": f"{type(error).__name__}: {error}", **report})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pretraining", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--worker", required=True, type=int)
    parser.add_argument("--joint-steps", type=int, default=3600)
    args = parser.parse_args()
    if min(args.worker, args.joint_steps) < 1:
        parser.error("pretraining PID and joint steps must be positive")
    campaign(args)


if __name__ == "__main__":
    main()
