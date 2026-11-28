"""Complete and verify the ten-hour native streaming experiment."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import sleep
from types import SimpleNamespace

from models.duplex_lm import file_sha256, load_checkpoint
from training.train_duplex_text import TextBatches, evaluate, write_json


DURATION = 36_000
FEEDBACK_FRACTION = 0.8
EPISODE_SEED = 67361
MEMORY_SEED = 60217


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
            "pretraining_text_test": pretrain["test"],
        }
        write_json(result_path, {"phase": "training_controller", **report})
        target = args.output / "joint"
        tokenizer = args.pretraining / "tokenizer.json"
        if not (target / "status.json").is_file():
            run("training.train_parallel_stream", "--base", args.pretraining / "checkpoint.pt",
                "--tokenizer", tokenizer, "--output", target, "--batch", 24, "--steps", args.joint_steps,
                "--idle-dynamics", "--feedback-fraction", FEEDBACK_FRACTION)
        controller = json.loads((target / "status.json").read_bytes())
        if controller["phase"] != "finished" or file_sha256(target / "checkpoint.pt") != controller["checkpoint_sha256"]:
            raise RuntimeError("expected a verified completed joint checkpoint")
        if controller["settings"]["initialization"] != pretrain["checkpoint_sha256"]:
            raise RuntimeError("joint checkpoint training must use the verified pretraining result")
        if (controller["settings"]["idle_dynamics"], controller["settings"]["feedback_fraction"]) != (
            True, FEEDBACK_FRACTION,
        ):
            raise RuntimeError("joint checkpoint used different interaction training options")
        report["joint_checkpoint_sha256"] = controller["checkpoint_sha256"]
        write_json(result_path, {"phase": "checking_interaction", **report})
        evaluation = args.output / "runtime"
        if not (evaluation / "report.json").is_file():
            run("evaluation.eval_parallel_runtime", "--checkpoint", target / "checkpoint.pt",
                "--tokenizer", tokenizer, "--output", evaluation, "--device", "cpu",
                "--episode-seed", EPISODE_SEED, "--memory-seed", MEMORY_SEED)
        runtime = json.loads((evaluation / "report.json").read_bytes())
        if runtime["checkpoint_sha256"] != controller["checkpoint_sha256"]:
            raise RuntimeError("runtime report references a different checkpoint")
        if (runtime["episode_seed"], runtime["memory_seed"]) != (EPISODE_SEED, MEMORY_SEED):
            raise RuntimeError("runtime report uses different evaluation seeds")
        report["runtime_report_sha256"] = file_sha256(evaluation / "report.json")
        if args.corpus is not None:
            corpus = TextBatches(args.corpus)
            if corpus.digest != pretrain["settings"]["text_manifest_sha256"]:
                raise RuntimeError("text benchmark does not match the original corpus")
            model, _ = load_checkpoint(target / "checkpoint.pt", tokenizer)
            batch = pretrain["settings"]["batch"]
            eval_batches, remainder = divmod(pretrain["test"]["en"]["tokens"], batch * model.config.window)
            if not eval_batches or remainder:
                raise RuntimeError("invalid pretraining text benchmark configuration")
            options = SimpleNamespace(batch=batch, eval_batches=eval_batches)
            report["joint_text_test"] = evaluate(model.to("cuda"), corpus, "test", options, "cuda")
        write_json(result_path, {"phase": "finished", **report})
    except BaseException as error:
        write_json(result_path, {"phase": "failed", "error": f"{type(error).__name__}: {error}", **report})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pretraining", required=True, type=Path)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--worker", required=True, type=int)
    parser.add_argument("--joint-steps", type=int, default=3600)
    args = parser.parse_args()
    if min(args.worker, args.joint_steps) < 1:
        parser.error("pretraining PID and joint steps must be positive")
    campaign(args)


if __name__ == "__main__":
    main()
