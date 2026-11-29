"""Publish the research window's aggregate counters and completed benchmark receipts."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import subprocess
from time import sleep

from evaluation.verify_mutable_graph import atomic_json
from models.file_hash import file_sha256


DESTINATION = Path("experiments/coded_memory/mutable_graph")
FILES = {
    "endurance-progress.json": Path("endurance/progress.json"),
    "endurance-shared-progress.json": Path("endurance-shared/progress.json"),
    "endurance-single-store-progress.json": Path("endurance-single-store/progress.json"),
    "endurance-target-blocks-progress.json": Path("endurance-target-blocks/progress.json"),
    "full-graph-report.json": Path("wikidata-audit/report.json"),
    "growth-report.json": Path("growth/report.json"),
    "association-report.json": Path("association/report.json"),
}
FOLLOW_UP = {
    "full-graph-row-delta-report.json": Path("wikidata-row-delta/report.json"),
    "growth-row-delta-report.json": Path("growth-row-delta/report.json"),
    "archive-report.json": Path("archive/report.json"),
    "deep-shared-report.json": Path("deep-shared/report.json"),
    "association-encoder-report.json": Path("association-encoder/report.json"),
    "repeated-paths-report.json": Path("repeated-paths/report.json"),
    "fewrel-direction-report.json": Path("fewrel-direction/report.json"),
    "full-graph-current-report.json": Path("wikidata-current/report.json"),
    "archive-columns-report.json": Path("archive-columns/report.json"),
    "archive-columns-random-ids-report.json": Path("archive-columns-relabelled/report.json"),
    "archive-columns-random-ids-dictionary-report.json": Path("archive-columns-relabelled-dense/report.json"),
    "archive-columns-dense-ids-report.json": Path("archive-columns-dense/report.json"),
    "crash-recovery-report.json": Path("crash-recovery/report.json"),
    "seekable-overlay-report.json": Path("seekable-overlay/report.json"),
    "growth-smaller-shards-report.json": Path("growth-smaller-shards/report.json"),
    "hub-blocks-report.json": Path("hub-blocks/report.json"),
    "hub-runtime-report.json": Path("hub-runtime/report.json"),
}


def git(*args):
    return subprocess.check_output(["git", *args], text=True, timeout=60).strip()


def publish(root, branch, start):
    if git("branch", "--show-current") != branch:
        raise RuntimeError("publisher must stay on the research branch")
    if git("diff", "--cached", "--name-only"):
        raise RuntimeError("repository already has staged changes")
    files = {}
    for name, source in {**FILES, **FOLLOW_UP}.items():
        path = root / source
        if path.is_file():
            data = json.loads(path.read_bytes())
            if data["phase"] == "complete" or name.startswith("endurance-"):
                files[name] = data
    elapsed = (datetime.now(timezone.utc) - start).total_seconds()
    complete = (elapsed >= 43200 and FILES.keys() <= files.keys()
                and all(report["phase"] == "complete" for report in files.values()))
    for filename, result in files.items():
        atomic_json(DESTINATION / filename, result)
    status = DESTINATION / "campaign.json"
    atomic_json(status, {"phase": "complete" if complete else "running",
                         "started_utc": start.isoformat(), "updated_utc": datetime.now(timezone.utc).isoformat(),
                         "elapsed_seconds": elapsed, "minimum_seconds": 43200,
                         "reports": {name: file_sha256(DESTINATION / name) for name in files}})
    git("add", "--", str(status), *(str(DESTINATION / name) for name in files))
    git("diff", "--cached", "--check")
    git("commit", "-m", "Archive mutable graph research progress")
    git("push", "origin", f"HEAD:refs/heads/{branch}")
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--started", type=datetime.fromisoformat, required=True)
    parser.add_argument("--interval", type=int, default=1200)
    parser.add_argument("--branch", default="research/coded-memory")
    args = parser.parse_args()
    if args.started.utcoffset() is None or args.interval < 1:
        parser.error("provide a timezone-aware start time and positive publishing interval")
    while True:
        try:
            if publish(args.root, args.branch, args.started):
                return
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            print(f"publication pending: {error}", flush=True)
        remaining = 43200 - (datetime.now(timezone.utc) - args.started).total_seconds()
        sleep(min(args.interval, max(60, remaining)))


if __name__ == "__main__":
    main()
