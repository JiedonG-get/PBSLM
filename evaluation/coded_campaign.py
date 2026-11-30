"""Verify the ten-hour run, freeze its reader and complete the preregistered studies."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from time import sleep

from models.duplex_lm import file_sha256
from training.train_duplex_text import write_json


def read(path):
    return json.loads(path.read_bytes())


def alive(pid):
    path = Path("/proc", str(pid), "stat")
    return path.exists() and not path.read_text().rsplit(") ", 1)[-1].startswith("Z ")


def invoke(module, *arguments):
    subprocess.run([sys.executable, "-B", "-u", "-m", module, *map(str, arguments)], check=True)


def campaign(args):
    args.output.mkdir(parents=True, exist_ok=True)
    state = args.output / "status.json"
    if state.exists() and read(state).get("phase") == "finished":
        return
    report = {"format": "pbslm.coded.campaign.v1"}
    try:
        write_json(state, {**report, "phase": "waiting_for_training"})
        while not (args.training / "report.json").exists():
            if not alive(args.pid):
                raise RuntimeError("the ten-hour trainer stopped before publishing its final report")
            sleep(30)
        training = read(args.training / "report.json")
        if training["phase"] != "finished" or training["effective_seconds"] < 36000:
            raise RuntimeError("the trainer did not reach ten effective hours")
        if file_sha256(args.training / "best.pt") != training["best_sha256"]:
            raise ValueError("the selected reader differs from its final training report")
        reader = args.output / "reader.pt"
        if reader.exists():
            if file_sha256(reader) != training["best_sha256"]:
                raise ValueError("a different reader already owns this campaign")
        else:
            shutil.copyfile(args.training / "best.pt", reader)
        shutil.copyfile(args.training / "report.json", args.output / "reader-training.json")
        report.update(effective_training_seconds=training["effective_seconds"], reader_sha256=training["best_sha256"])
        operations = (
            ("held_out", "evaluation.eval_coded_memory", ("--checkpoint", reader,
                                                       "--training-report", args.output / "reader-training.json")),
            ("online_growth", "evaluation.coded_online_growth", ("--checkpoint", reader)),
            ("duplex", "evaluation.coded_duplex_replay", ("--checkpoint", reader, "--knowledge",
                args.output / "held_out/knowledge-8192.cdm", "--acoustic", args.acoustic,
                "--speech", args.speech, "--espeak", args.espeak, "--scenes", 24)),
        )
        for name, module, arguments in operations:
            destination = args.output / name
            write_json(state, {**report, "phase": name})
            if not (destination / "report.json").exists():
                if destination.exists():
                    raise RuntimeError(f"{name} contains an interrupted run; inspect its evidence before retrying")
                invoke(module, *arguments, "--output", destination)
            evidence = read(destination / "report.json")
            if evidence["phase"] != "finished" or evidence["checkpoint_sha256"] != training["best_sha256"]:
                raise ValueError(f"{name} does not reference the selected ten-hour reader")
            report[f"{name}_report_sha256"] = file_sha256(destination / "report.json")
        for size in (512, 8192, 65536, 1048576):
            for device in ("cpu", "cuda"):
                target = args.output / f"resource-{size}-{device}.json"
                if not target.exists():
                    invoke("evaluation.coded_resource_benchmark", "--checkpoint", reader, "--knowledge",
                           args.output / f"held_out/knowledge-{size}.cdm", "--device", device,
                           "--queries", 1024, "--output", target)
        report["phase"] = "finished"
        report["reader_bytes"] = reader.stat().st_size
        write_json(state, report)
    except BaseException as error:
        write_json(state, {**report, "phase": "failed", "error": f"{type(error).__name__}: {error}"})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--acoustic", type=Path, required=True)
    parser.add_argument("--speech", type=Path, required=True)
    parser.add_argument("--espeak", default="espeak-ng")
    campaign(parser.parse_args())


if __name__ == "__main__":
    main()
