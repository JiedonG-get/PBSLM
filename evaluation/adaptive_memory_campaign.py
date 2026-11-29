"""Publish intermediate and audited final results of the six-hour memory run."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from shutil import copyfile, disk_usage
import subprocess
import sys
from time import sleep

from models.file_hash import file_sha256
from training.train_duplex_text import write_json


ROOT = Path("experiments/coded_memory/adaptive_memory")
OPTS = (("memory", "final-memory", 8, "best"), ("memory", "final-memory-last", 8, "latest"),
        ("wiki-memory", "final-wiki", 8, "best"), ("wiki-memory", "final-wiki-int4", 4, "best"),
        ("wiki-plain", "wiki-plain-bench", 4, "best"), ("wiki-qat", "wiki-qat-bench", 4, "best"),
        ("wiki-long-training", "wiki-long-trained-bench", 6, "best"),
        ("wiki-long-training", "wiki-long-trained-wide", 6, "best"))
TRAINERS = ("memory", "plain", "wiki-memory", "wiki-plain", "wiki-qat", "wiki-long-training")
DATASETS = ("nq_open", "trivia_qa")
QA = tuple(f"{pipeline}-{dataset}.json"
           for pipeline in ("dense", "adapted", "ranked", "compact", "distilled") for dataset in DATASETS)


def json_file(path):
    if path.is_file():
        return json.loads(path.read_bytes())
    return None


def latest_metric(path):
    if not path.is_file():
        return None
    for line in reversed(path.read_text().splitlines()):
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    return None


def audited(folder):
    report_path = folder / "report.json"
    audit = json_file(folder / "independent-audit.json")
    if audit is None:
        return False
    report = json_file(report_path)
    return (audit["exact"] and audit["report_sha256"] == file_sha256(report_path)
            and report["weights_sha256"] == file_sha256(folder / "weights.npz")
            and audit["decoded_values"] == {name: result["values"] for name, result in report["families"].items()})


def benchmark(run, training, bench, bits, checkpoint_type, standard):
    output = run / bench
    training_report = json_file(run / training / "report.json")
    if audited(output) or training_report is None:
        return
    checkpoint = run / training / f"{checkpoint_type}.pt"
    if training_report[f"{checkpoint_type}_sha256"] != file_sha256(checkpoint):
        raise ValueError("completed training receipt differs from the selected checkpoint")
    if output.is_dir() and not (output / "report.json").is_file():
        archived = output.with_name(bench + "-interrupted-" + datetime.now(timezone.utc).strftime("%H%M%S"))
        output.rename(archived)
    if bench == "wiki-long-trained-wide":
        data = run / "wiki-volume.npz"
    elif training == "wiki-long-training":
        data = run / "wiki-long-context.npz"
    elif "wiki" in training:
        data = run / "wiki.npz"
    else:
        data = standard
    common = [sys.executable, "-B", "-u", "-m", "evaluation.adaptive_memory_codec_study",
              "--data", str(data), "--output", str(output)]
    with (run / f"{bench}.log").open("a", encoding="utf-8") as log:
        if not (output / "report.json").is_file():
            subprocess.run([*common, "--checkpoint", str(checkpoint), "--weight-bits", str(bits)],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        subprocess.run([*common, "--audit"], stdout=log, stderr=subprocess.STDOUT, check=True)
    if not audited(output):
        raise ValueError("benchmark and audit receipts disagree")


def publish(args, state, bench_folders):
    branch = subprocess.check_output(["git", "branch", "--show-current"], text=True).strip()
    if branch != args.branch or subprocess.check_output(["git", "diff", "--cached", "--name-only"], text=True).strip():
        raise ValueError("publication requires the expected branch and an empty Git stage")
    index = ROOT / "progress.json"
    write_json(index, state)
    files = [str(index)]
    sources = {"wiki-manifest.json": args.run / "wiki.json", "dense-index.json": args.run / "dense" / "report.json"}
    sources.update({name: args.run / name for name in QA})
    sources.update({f"query-pq-{dataset}.json": args.run / f"query-pq-{dataset}" / "report.json" for dataset in DATASETS})
    sources["adapted-training.json"] = args.run / "adapted" / "report.json"
    sources["distill-training.json"] = args.run / "distill" / "report.json"
    sources["wiki-long-training-manifest.json"] = args.run / "wiki-long-training.json"
    for name in TRAINERS:
        folder = args.run / name
        sources[f"{name}-training.json"] = folder / "report.json"
        if (folder / "report.json").is_file():
            sources[f"{name}-metrics.jsonl"] = folder / "metrics.jsonl"
    for name in bench_folders:
        folder = args.run / name
        if audited(folder):
            for basename in ("report.json", "weights.npz", "independent-audit.json"):
                sources[f"{name}-{basename}"] = folder / basename
    for name, source in sources.items():
        if source.is_file():
            target = ROOT / name
            copyfile(source, target)
            files.append(str(target))
    subprocess.run(["git", "add", "-f", "--", *files], check=True)
    subprocess.run(["git", "diff", "--cached", "--check"], check=True)
    status = subprocess.run(["git", "diff", "--cached", "--quiet"], check=False).returncode
    if status == 1:
        subprocess.run(["git", "commit", "-m", f"Archive adaptive memory progress at {state['wall_seconds']} seconds"], check=True)
    elif status:
        raise RuntimeError("could not determine whether staged data changed")
    subprocess.run(["git", "push", "origin", f"HEAD:refs/heads/{args.branch}"], check=True)


def run(args):
    publication = 0.
    bench_folders = ("early-memory-v2", "plain-bench", "early-wiki-bench", "int4-wiki-bench", *(option[1] for option in OPTS))
    while True:
        now = datetime.now(timezone.utc)
        seconds = int((now - args.started).total_seconds())
        free = disk_usage(args.run).free
        if free < 10 * (1 << 30):
            raise RuntimeError("adaptive research reached the disk headroom reserve")
        trained = {name: json_file(args.run / name / "report.json") is not None for name in TRAINERS}
        checks = {name: audited(args.run / name) for name in bench_folders}
        qa = {name: (args.run / name).is_file() for name in QA}
        main = json_file(args.run / "memory" / "report.json")
        done = bool(main and main["effective_seconds"] >= 21600 and all(trained.values())
                    and all(checks.values()) and all(qa.values()))
        state = {"phase": "complete" if done else "running", "start_utc": args.started.isoformat(),
                 "updated_utc": now.isoformat(), "wall_seconds": seconds, "disk_free_bytes": free,
                 "trainer_start_source_commit": {"memory": "5ff41d6", "plain": "5ff41d6", "wiki-memory": "5ff41d6"},
                 "training": {name: {"complete": trained[name], "latest": latest_metric(args.run / name / "metrics.jsonl")}
                              for name in TRAINERS}, "independent_decoding_verified": checks, "heldout_reports": qa,
                 "index_progress": json_file(args.run / "dense" / "progress.json")}
        if done:
            state["main_effective_seconds"] = main["effective_seconds"]
            state["qa_summary"] = {}
            for name in QA:
                evaluation = json_file(args.run / name)
                variants = {}
                for label, result in evaluation["results"].items():
                    if label == "fitted_candidate_ranker":
                        test = result["counts"]["test"]
                        exact = test["selected_correct"]
                    else:
                        test = result["test"]
                        exact = test["exact"]
                    gate = result["risk"]["test"]
                    variants[label] = {"correct": exact, "questions": test["questions"],
                                       "coverage": gate["coverage"], "answered_error_upper_95": gate["error_upper_95"]}
                state["qa_summary"][name] = variants
        write_json(args.run / "campaign.json", state)
        if done or now.timestamp() - publication >= args.publish_interval:
            try:
                publish(args, state, bench_folders)
                publication = now.timestamp()
            except (subprocess.SubprocessError, ValueError) as error:
                print(f"publication pending: {error}", flush=True)
                sleep(30)
                continue
        if done:
            return
        for training, name, bits, checkpoint in OPTS:
            try:
                benchmark(args.run, training, name, bits, checkpoint, args.standard)
            except (subprocess.SubprocessError, ValueError) as error:
                print(f"{name}: {error}", flush=True)
        sleep(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--standard", type=Path, required=True)
    parser.add_argument("--started", type=datetime.fromisoformat, required=True)
    parser.add_argument("--branch", default="research/coded-memory")
    parser.add_argument("--publish-interval", type=int, default=1200)
    args = parser.parse_args()
    if args.started.utcoffset() is None or args.publish_interval < 1:
        parser.error("provide a timezone-aware start time and positive publication interval")
    run(args)


if __name__ == "__main__":
    main()
