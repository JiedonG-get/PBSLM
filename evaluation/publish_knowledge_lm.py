"""Publish checked experiment receipts throughout the six-hour research window."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from shutil import disk_usage
import subprocess
from time import sleep

from evaluation.publish_mutable_graph_progress import git
from evaluation.verify_mutable_graph import atomic_json
from models.file_hash import file_sha256


DEST = Path("experiments/coded_memory/knowledge_lm")
FILES = {
    "growth-progress.json": "growth/progress.json",
    "tuple-report.json": "tuple/report.json",
    "generation-report.json": "generation/report.json",
    "revision-report.json": "revision/report.json",
    "paired-generation-report.json": "paired/report.json",
    "pointer-revision-report.json": "pointer-revision/report.json",
    "capacity-report.json": "capacity/report.json",
    "document-generation-report.json": "document/report.json",
    "document-supervised-report.json": "supervised/report.json",
    "document-focused-report.json": "focused/report.json",
    "field-actions-report.json": "field-actions/report.json",
    "field-actions-focused-report.json": "field-actions-focused/report.json",
    "live-fields-report.json": "live-fields/report.json",
    "million-capacity-report.json": "million-fixed/report.json",
    "document-pipeline-report.json": "pipeline/report.json",
    "generation-endurance-progress.json": "generation-endurance/progress.json",
    "relative-tuple-report.json": "relative-balanced/report.json",
    "sentence-verifier-report.json": "sentence-verifier/report.json",
    "natural-question-report.json": "natural/report.json",
    "natural-focused-report.json": "natural-focused/report.json",
    "two-hop-report.json": "two-hops/report.json",
    "long-label-report.json": "long-labels-final/report.json",
    "hub-report.json": "hub/report.json",
    "tuple-scope-report.json": "scope/report.json",
}


def publish(root, branch, started):
    if git("branch", "--show-current") != branch:
        raise RuntimeError("the publisher is on a different branch")
    if git("diff", "--cached", "--name-only"):
        raise RuntimeError("the Git index is in use")
    now = datetime.now(timezone.utc)
    reports = {}
    for name, relative in FILES.items():
        source = root / relative
        if source.is_file():
            content = json.loads(source.read_bytes())
            atomic_json(DEST / name, content)
            reports[name] = {"phase": content["phase"], "sha256": file_sha256(DEST / name)}
    elapsed = (now - started).total_seconds()
    complete = elapsed >= 21600 and FILES.keys() <= reports.keys() and all(
        item["phase"] == "complete" for item in reports.values())
    atomic_json(DEST / "campaign.json", {"phase": "complete" if complete else "running",
                "started_utc": started.isoformat(), "updated_utc": now.isoformat(), "elapsed_seconds": elapsed,
                "minimum_seconds": 21600, "available_disk_bytes": disk_usage(root).free, "reports": reports})
    files = [str(DEST / name) for name in (*reports, "campaign.json")]
    git("add", "--", *files)
    git("diff", "--cached", "--check")
    git("commit", "-m", "Publish knowledge language model experiment receipts", "--", *files)
    git("push", "origin", f"HEAD:refs/heads/{branch}")
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--started", type=datetime.fromisoformat, required=True)
    parser.add_argument("--interval", type=int, default=900)
    parser.add_argument("--branch", default="research/coded-memory")
    args = parser.parse_args()
    if args.started.utcoffset() is None or args.interval < 1:
        parser.error("use a timezone-aware start time and a positive reporting interval")
    while True:
        try:
            if publish(args.root, args.branch, args.started):
                return
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            print(f"publication pending: {error}", flush=True)
        remaining = 21600 - (datetime.now(timezone.utc) - args.started).total_seconds()
        sleep(min(args.interval, max(60, remaining)))


if __name__ == "__main__":
    main()
