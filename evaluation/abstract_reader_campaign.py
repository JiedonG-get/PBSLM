"""Monitor and publish the time-bounded abstract reader campaign."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from shutil import copyfile, disk_usage
import subprocess
import sys
from time import sleep

from models.file_hash import file_sha256


DATASETS = ("nq_open", "trivia_qa")
VARIANTS = ("slot-pointer", "slot-pointer-lexical")
TRIALS = (("slot-pointer", "slot-pointer", "best"),
          ("slot-pointer-lexical", "slot-pointer-lexical", "best"),
          ("slot-pointer-latest", "slot-pointer", "latest"))
DESTINATION = Path("experiments/coded_memory/abstract_reader")


def write_json(path, value):
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def exists(name):
    return name.is_file() and name.stat().st_size > 0


def training_metrics(run):
    path = run / "metrics.jsonl"
    if not exists(path):
        return None
    lines = path.read_text().splitlines()
    for line in reversed(lines):
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    return None


def evaluate(args, name, variant, selection, dataset=None):
    run = args.run / variant
    checkpoint = run / f"{selection}.pt"
    receipt = json.loads((run / "report.json").read_bytes())
    checkpoint_hash = receipt[f"{selection}_sha256"]
    if receipt["phase"] != "finished" or checkpoint_hash != file_sha256(checkpoint):
        raise ValueError(f"{name} checkpoint does not match its completed training report")
    if dataset is None:
        name = f"{name}-counterfactual"
        command = ["evaluation.slot_pointer_counterfactual"]
    else:
        name = f"{name}-{dataset}"
        command = ["evaluation.eval_slot_pointer", "--questions", str(args.questions / f"external-{dataset}"),
                   "--knowledge", str(args.knowledge), "--cache", str(args.run / f"{dataset}-bm25.sqlite3")]
    output = args.run / f"{name}.json"
    command = [sys.executable, "-B", "-u", "-m", *command, "--reader", str(checkpoint),
               "--output", str(output), "--device", "cuda"]
    with (args.run / f"{name}.log").open("a", encoding="utf-8") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    result = json.loads(output.read_bytes())
    stage_matches = result["test_only"] if dataset is None else result["stage"] == "heldout"
    if not stage_matches or result["reader_sha256"] != checkpoint_hash:
        raise ValueError(f"evaluation receipt does not match the {name} model")


def study_names():
    return [f"{name}-{dataset}.json" for name, _, _ in TRIALS for dataset in (*DATASETS, "counterfactual")]


def collect(run):
    artifacts = {}
    for dataset in DATASETS:
        paths = {f"direct-{dataset}.json": run / f"direct-{dataset}" / "report.json",
                 f"preview-{dataset}.json": run / f"preview-{dataset}.json"}
        artifacts.update({name: path for name, path in paths.items() if exists(path)})
    artifacts.update({name: run / name for name in study_names() if exists(run / name)})
    for variant in VARIANTS:
        path = run / variant
        if exists(path / "report.json"):
            receipt = json.loads((path / "report.json").read_bytes())
            if receipt["best_sha256"] != file_sha256(path / "best.pt"):
                raise ValueError("completed pointer checkpoint failed verification")
            artifacts.update({f"{variant}-training.json": path / "report.json",
                              f"{variant}-metrics.jsonl": path / "metrics.jsonl",
                              f"{variant}-best.pt": path / "best.pt"})
            if variant == "slot-pointer":
                if receipt["latest_sha256"] != file_sha256(path / "latest.pt"):
                    raise ValueError("final pointer checkpoint failed verification")
                artifacts["slot-pointer-latest.pt"] = path / "latest.pt"
    return artifacts


def final_results(artifacts):
    results = {}
    for trial, _, _ in TRIALS:
        tables = {}
        for dataset in DATASETS:
            report = json.loads(artifacts[f"{trial}-{dataset}.json"].read_bytes())
            test, certified = report["counts"]["test"], report["risk"]["test"]
            exact = test["exact"] / test["questions"]
            risk = certified["error_upper_95"]
            passed = (report["parameters"] < 100_000_000 and exact >= .30 and certified["coverage"] >= .20
                      and risk is not None and risk <= .01)
            tables[dataset] = {"exact_match": exact, "coverage": certified["coverage"], "error_upper_95": risk, "pass": passed}
        results[trial] = {"reports": tables, "pass_joint": all(entry["pass"] for entry in tables.values())}
    return results


def publish(args, state):
    if subprocess.check_output(["git", "branch", "--show-current"], text=True).strip() != args.branch:
        raise ValueError("publisher requires the designated research branch")
    if subprocess.check_output(["git", "diff", "--cached", "--name-only"], text=True).strip():
        raise ValueError("publisher found an existing staged change")
    output = DESTINATION / "progress.json"
    write_json(output, state)
    files = [str(output)]
    for name, path in collect(args.run).items():
        target = DESTINATION / name
        copyfile(path, target)
        files.append(str(target))
    subprocess.run(["git", "add", "-f", "--", *files], check=True)
    subprocess.run(["git", "diff", "--cached", "--check"], check=True)
    if subprocess.run(["git", "diff", "--cached", "--quiet"], check=False).returncode == 1:
        subprocess.run(["git", "commit", "-m", f"Archive abstract reader campaign progress at {state['elapsed_seconds']} seconds"],
                       check=True)
    subprocess.run(["git", "push", "origin", f"HEAD:refs/heads/{args.branch}"], check=True)


def run(args):
    publication = 0.
    retries = {}
    while True:
        now = datetime.now(timezone.utc)
        elapsed = (now - args.started).total_seconds()
        free = disk_usage(args.run).free
        if free < 10 * (1 << 30):
            raise RuntimeError("abstract reader campaign reached the disk headroom reserve")
        artifacts = collect(args.run)
        expected = study_names()
        expected.extend(f"direct-{dataset}.json" for dataset in DATASETS)
        complete = all(name in artifacts for name in expected) and elapsed >= args.minimum_seconds
        state = {"phase": "complete" if complete else "running", "started_utc": args.started.isoformat(),
                 "updated_utc": now.isoformat(), "minimum_seconds": args.minimum_seconds, "elapsed_seconds": int(elapsed),
                 "disk_free_bytes": free, "trainers": {variant: training_metrics(args.run / variant) for variant in VARIANTS},
                 "completed_evaluations": [name for name in expected if name in artifacts]}
        if complete:
            state["joint_acceptance"] = final_results(artifacts)
        write_json(args.run / "campaign.json", state)
        if complete or now.timestamp() - publication >= args.publish_interval:
            try:
                publish(args, state)
                publication = now.timestamp()
            except (subprocess.SubprocessError, ValueError) as error:
                print(f"publication pending: {error}", flush=True)
                sleep(60)
                continue
        if complete:
            return
        for name, variant, selection in TRIALS:
            if f"{variant}-training.json" not in artifacts:
                continue
            for dataset in (*DATASETS, None):
                key = f"{name}-{dataset or 'counterfactual'}.json"
                if key in artifacts or retries.get(key, 0) >= 3:
                    continue
                try:
                    evaluate(args, name, variant, selection, dataset)
                except (subprocess.SubprocessError, ValueError) as error:
                    retries[key] = retries.get(key, 0) + 1
                    print(f"{key}: attempt {retries[key]}: {error}", flush=True)
        sleep(60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("run", "questions", "knowledge"):
        parser.add_argument(f"--{path}", type=Path, required=True)
    parser.add_argument("--started", type=datetime.fromisoformat, required=True)
    parser.add_argument("--minimum-seconds", type=int, default=21600)
    parser.add_argument("--publish-interval", type=int, default=1800)
    parser.add_argument("--branch", default="research/coded-memory")
    args = parser.parse_args()
    if args.started.utcoffset() is None or min(args.minimum_seconds, args.publish_interval) < 1:
        parser.error("use a timezone-aware start time and positive durations")
    run(args)


if __name__ == "__main__":
    main()
