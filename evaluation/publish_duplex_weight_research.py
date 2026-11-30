"""Publish bounded dense-growth research receipts to the configured branch."""

import argparse
import json
from pathlib import Path
from subprocess import SubprocessError
from time import sleep

from evaluation.publish_mutable_graph_progress import git
from training.train_duplex_text import write_json


DESTINATION = Path("experiments/coded_memory/dense_weight_growth")


def publish(run, branch):
    if git("branch", "--show-current") != branch:
        raise RuntimeError("publisher must stay on its configured research branch")
    progress = json.loads((run / "progress.json").read_bytes())
    paths = []
    for name in ("progress.json", "manifest.json", "facts.json", "initial.json", "evaluations.json", "report.json"):
        path = run / name
        if path.is_file():
            target = DESTINATION / name
            write_json(target, json.loads(path.read_bytes()))
            paths.append(str(target))
    if git("status", "--porcelain", "--", *paths):
        git("add", "--", *paths)
        git("commit", "-m", "Publish dense PBSLM weight research progress", "--", *paths)
    git("push", "origin", f"HEAD:refs/heads/{branch}")
    return progress["phase"] == "complete" and (run / "report.json").is_file()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--branch", default="research/coded-memory")
    parser.add_argument("--interval", type=int, default=600)
    args = parser.parse_args()
    if args.interval < 1:
        parser.error("the publication interval must be positive")
    while True:
        try:
            if publish(args.run, args.branch):
                break
        except (OSError, RuntimeError, SubprocessError) as error:
            print(f"publication pending: {error}", flush=True)
        sleep(args.interval)


if __name__ == "__main__":
    main()
