"""Publish current receipts until the concept research window and required audits are complete."""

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


DEST = Path("experiments/coded_memory/concept_memory")
REQUIRED = {
    "endurance-progress.json": Path("endurance/progress.json"),
    "lexical-endurance-progress.json": Path("lexical-endurance/progress.json"),
    "wordnet-endurance-progress.json": Path("wordnet-endurance/progress.json"),
    "wic-report.json": Path("wic/report.json"),
    "inventory-report.json": Path("inventory/report.json"),
    "duplex-report.json": Path("duplex/report.json"),
    "open-qa-report.json": Path("open-qa/report.json"),
}
SUPPLEMENTS = {
    "chinese-wic-report.json": Path("chinese-wic/report.json"),
    "prototype-report.json": Path("prototypes/report.json"),
    "induction-report.json": Path("induction/report.json"),
    "inventory-typed-report.json": Path("inventory-typed/report.json"),
    "metric-report.json": Path("metric/report.json"),
    "alias-transfer-report.json": Path("alias-transfer/report.json"),
    "hypernym-report.json": Path("hypernyms/report.json"),
    "fusion-report.json": Path("fusion/report.json"),
    "proposer-audit-report.json": Path("proposer-audit/report.json"),
    "single-pass-report.json": Path("single-pass/report.json"),
    "proposer-single-pass-report.json": Path("proposer-single-pass/report.json"),
    "exemplar-report.json": Path("exemplars/report.json"),
    "gloss-ranker-report.json": Path("gloss-ranker/report.json"),
    "gloss-deep-report.json": Path("gloss-deep/report.json"),
    "anchor-report.json": Path("anchor/report.json"),
    "cascade-report.json": Path("cascade/report.json"),
    "cascade-shared-report.json": Path("cascade-shared/report.json"),
    "open-vocabulary-report.json": Path("open-vocabulary/report.json"),
    "open-vocabulary-matched-report.json": Path("open-vocabulary-matched/report.json"),
    "bilingual-report.json": Path("bilingual-final/report.json"),
    "proposer-gloss-report.json": Path("proposer-gloss-final/report.json"),
    "masked-alignment-report.json": Path("masked-alignment/report.json"),
}


def publish(root, started, branch):
    if git("branch", "--show-current") != branch or git("diff", "--cached", "--name-only"):
        raise RuntimeError("wait for the research branch to be available")
    now = datetime.now(timezone.utc)
    published = {}
    for name, source in {**REQUIRED, **SUPPLEMENTS}.items():
        path = root / source
        if path.is_file():
            data = json.loads(path.read_bytes())
            atomic_json(DEST / name, data)
            published[name] = {"sha256": file_sha256(DEST / name), "phase": data["phase"]}
    elapsed = (now - started).total_seconds()
    complete = elapsed >= 43200 and REQUIRED.keys() <= published.keys() and all(
        receipt["phase"] == "complete" for receipt in published.values())
    status = {"phase": "complete" if complete else "running", "started_utc": started.isoformat(),
              "updated_utc": now.isoformat(), "elapsed_seconds": elapsed, "minimum_seconds": 43200,
              "available_disk_bytes": disk_usage(root).free, "reports": published}
    path = DEST / "campaign.json"
    atomic_json(path, status)
    git("add", "--", str(path), *(str(DEST / name) for name in published))
    git("diff", "--cached", "--check")
    git("commit", "-m", "Publish concept memory research receipts")
    git("push", "origin", f"HEAD:refs/heads/{branch}")
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--started", type=datetime.fromisoformat, required=True)
    parser.add_argument("--interval", type=int, default=1200)
    parser.add_argument("--branch", default="research/coded-memory")
    args = parser.parse_args()
    if args.started.utcoffset() is None or args.interval < 60:
        parser.error("provide a timezone-aware start and an interval of at least 60 seconds")
    while True:
        try:
            if publish(args.root, args.started, args.branch):
                break
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            print(f"publication pending: {error}", flush=True)
        remaining = 43200 - (datetime.now(timezone.utc) - args.started).total_seconds()
        sleep(min(args.interval, max(60, remaining)))


if __name__ == "__main__":
    main()
