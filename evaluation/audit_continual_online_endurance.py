"""Independently verify a completed prefix or final endurance run."""

import argparse
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import subprocess

from evaluation.continual_online_endurance import ARMS, DURATION_SECONDS, aggregate, verify_audit
from evaluation.timed_feedback_holdout import FIXTURES, has_claim, load_scenarios
from runtime.online_learning import active_feedback


ROOT = Path(__file__).resolve().parents[1]
UPDATES_PER_EPISODE = 5


def read_completed_pairs(path, complete_pairs, *, finished):
    if type(complete_pairs) is not int or complete_pairs < 1:
        raise ValueError("at least one completed pair is required")
    digest = hashlib.sha256()
    episodes = {arm: [] for arm in ARMS}
    with path.open("rb") as stream:
        for pair in range(complete_pairs):
            for arm in (ARMS if pair % 2 == 0 else ARMS[::-1]):
                line = stream.readline()
                if not line.endswith(b"\n"):
                    raise ValueError(f"missing completed row for pair {pair}, {arm}")
                row = json.loads(line)
                if (row["pair"], row["arm"]) != (pair, arm):
                    raise ValueError(f"unexpected episode order at pair {pair}, {arm}")
                if row["adapter_version"] != (pair + 1) * UPDATES_PER_EPISODE:
                    raise ValueError(f"unexpected adapter version at pair {pair}, {arm}")
                digest.update(line)
                episodes[arm].append(row)
        if finished and stream.read(1):
            raise ValueError("finished trace contains rows beyond its declared pair count")
    return episodes, digest.hexdigest()


def verify_saved_ledger(path, version, reopened, case):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise ValueError(f"SQLite integrity check failed for {path.name}")
        saved_version, saved_hash, weights = db.execute(
            "SELECT version, sha256, weights FROM adapter_state"
        ).fetchone()
        rows = [
            {"action": json.loads(action), **json.loads(receipt)}
            for action, receipt in db.execute("SELECT action, receipt FROM updates ORDER BY version")
        ]
    audit_hash = verify_audit(rows, version)
    active = [record.event_id for record in active_feedback(row["action"] for row in rows)]
    if saved_version != version or reopened["version"] != version:
        raise ValueError(f"stored or reopened adapter version mismatch for {path.name}")
    if not (hashlib.sha256(weights).hexdigest() == saved_hash == reopened["sha256"] == audit_hash):
        raise ValueError(f"stored or reopened checkpoint hash mismatch for {path.name}")
    if rows[-1]["active_feedback_ids"] != active:
        raise ValueError(f"final active feedback disagrees with audit replay for {path.name}")
    if reopened["held_answer_correct"] != has_claim(reopened["held_answer"], case["later_answer"], ()):
        raise ValueError(f"reopened answer score disagrees with the final case for {path.name}")
    return {"version": version, "sha256": saved_hash, "active_feedback_ids": active}


def verify_source(report):
    provenance = report["provenance"]
    if provenance["git_status"] or not provenance["git_commit"]:
        raise ValueError("endurance run did not capture a clean pinned checkout")
    for name, expected in provenance["source_sha256_at_capture"].items():
        source = subprocess.check_output(["git", "show", f"{provenance['git_commit']}:{name}"], cwd=ROOT)
        if hashlib.sha256(source).hexdigest() != expected:
            raise ValueError(f"source checksum mismatch for {name}")
    if report["fixture_sha256"] != hashlib.sha256(FIXTURES.read_bytes()).hexdigest():
        raise ValueError("fixture checksum mismatch")


def audit(directory, *, require_finished=False):
    state = json.loads((directory / "status.json").read_bytes())
    finished = state["phase"] == "finished"
    if state["phase"] not in ("running", "finished"):
        raise ValueError(f"endurance run is {state['phase']}")
    if require_finished and not finished:
        raise ValueError("endurance run is still in progress")
    elapsed = state["workload_seconds"]
    if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("invalid elapsed workload time")
    pairs = state["complete_pairs"]
    episodes, digest = read_completed_pairs(directory / "episodes.jsonl", pairs, finished=finished)
    arms = {arm: aggregate(episodes[arm]) for arm in ARMS}
    result = {
        "format": "pbslm.endurance_audit.v1",
        "phase": state["phase"],
        "completed_pairs": pairs,
        "workload_seconds": elapsed,
        "minimum_duration_verified": False,
        "episode_prefix_sha256": digest,
        "arms": arms,
    }
    if finished:
        report = json.loads((directory / "summary.json").read_bytes())
        if (report["format"] != "pbslm.continual_online_endurance.v1"
                or report["completed_pairs"] != pairs or report["workload_seconds"] != elapsed):
            raise ValueError("final summary and terminal status disagree")
        verify_source(report)
        case = {row["id"]: row for row in load_scenarios(FIXTURES.read_bytes())}[episodes[ARMS[0]][-1]["case"]]
        result["git_commit"] = report["provenance"]["git_commit"]
        result["gpu"] = report["provenance"]["gpu"]
        for arm in ARMS:
            saved = report["arms"][arm]
            if {key: value for key, value in saved.items() if key != "reopened"} != arms[arm]:
                raise ValueError(f"independently computed counts disagree for {arm}")
            arms[arm]["persisted"] = verify_saved_ledger(
                directory / f"{arm}.sqlite3", episodes[arm][-1]["adapter_version"], saved["reopened"], case,
            )
        result["minimum_duration_verified"] = (
            report["pair_limit"] is None and elapsed >= max(DURATION_SECONDS, report["duration_requested_seconds"])
        )
        if require_finished and not result["minimum_duration_verified"]:
            raise ValueError("the finished run did not meet the requested endurance duration")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--require-finished", action="store_true")
    args = parser.parse_args()
    try:
        result = audit(args.run_directory, require_finished=args.require_finished)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
