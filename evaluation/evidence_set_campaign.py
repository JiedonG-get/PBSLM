"""Run and publish the timed evidence-verification campaign."""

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
from evaluation.audit_answer_signals import experiments, label as signal_label, summarize as summarize_signals


OUT = Path("experiments/coded_memory/evidence_sets")
DATASETS = ("nq", "trivia")
VARIANTS = ("span", "source", "neural", "frozen", "early", "final", "last")
EXTRA_REPORTS = ("auxiliary", "expanded-verifier", "expanded-nq", "expanded-trivia", "stable-nq", "stable-trivia",
                 "transfer-nq_open", "transfer-trivia_qa", "sample-control-nq_open", "sample-control-trivia_qa")


def read(path):
    return json.loads(path.read_bytes()) if path.is_file() else None


def launch(job, log):
    with log.open("ab") as stream:
        return subprocess.Popen([sys.executable, "-B", "-u", "-m", *map(str, job)], stdout=stream, stderr=subprocess.STDOUT)


def snapshot(source, target):
    if (target / "report.json").is_file():
        return
    target.mkdir(exist_ok=True)
    for name in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"):
        copyfile(source / name, target / name)
    settings = read(source / "run.json")["settings"]
    write_json(target / "report.json", {"phase": "snapshot", "best_sha256": file_sha256(target / "model.safetensors"),
               "settings": settings, "trainer_status_at_copy": read(source / "status.json")})


def export_last(source, target, report):
    import torch
    from safetensors.torch import save_file

    if (target / "report.json").is_file():
        return
    checkpoint = source / "latest.pt"
    if file_sha256(checkpoint) != report["latest_sha256"]:
        raise ValueError("last verifier checkpoint failed its training receipt")
    target.mkdir(exist_ok=True)
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"):
        copyfile(source / name, target / name)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    target_file = target / "model.safetensors"
    save_file({name: tensor.contiguous() for name, tensor in state["model"].items()}, target_file, metadata={"format": "pt"})
    write_json(target / "report.json", {"phase": "snapshot", "selection": "last_step", "best_sha256": file_sha256(target_file),
               "settings": report["settings"], "training": report["training"], "checkpoint_sha256": report["latest_sha256"]})


def publish(branch, run, state):
    if subprocess.check_output(["git", "branch", "--show-current"], text=True).strip() != branch:
        raise ValueError("campaign publisher must run on the research branch")
    if subprocess.check_output(["git", "diff", "--cached", "--name-only"]).strip():
        raise ValueError("index has staged changes")
    progress = OUT / "progress.json"
    write_json(progress, state)
    staged = [str(progress)]
    sources = {
        "training-plan.json": run / "trained-verifier" / "run.json",
        "training-initial.json": run / "trained-verifier" / "initial.json",
        "training-metrics.jsonl": run / "trained-verifier" / "metrics.jsonl",
        "training-report.json": run / "trained-verifier" / "report.json",
        "early-verifier-receipt.json": run / "early-verifier" / "report.json",
    }
    sources.update({f"{label}.json": run / label / "report.json" for label in EXTRA_REPORTS})
    for name in ("reread-nq", "reread-trivia", "reread-features-nq", "reread-features-trivia"):
        sources[f"{name}.json"] = run / name / "report.json"
    sources["signal-report.json"] = run / "signal-report.json"
    for dataset in ("nq_open", "trivia_qa"):
        sources[f"sample-{dataset}-audit.json"] = run / f"sample-{dataset}" / "independent-audit.json"
    for dataset in DATASETS:
        for seed in (614971, 782151, 915389):
            label = f"balanced-{dataset}-{seed}"
            sources[f"{label}.json"] = run / label / "report.json"
    for variant in (*VARIANTS, "lexical", "verified", "early-features", "final-features", "last-features"):
        for dataset in DATASETS:
            label = f"{variant}-{dataset}"
            sources[f"{label}.json"] = run / label / "report.json"
            if variant in VARIANTS and (run / label / "report.json").is_file():
                weights = run / label / "model.pt"
                if read(run / label / "report.json")["model_sha256"] != file_sha256(weights):
                    raise ValueError(f"{label} checkpoint hash differs from its receipt")
                sources[f"{label}.pt"] = weights
    training = read(run / "trained-verifier" / "report.json")
    if training:
        weights = run / "trained-verifier" / "model.safetensors"
        if training["best_sha256"] != file_sha256(weights):
            raise ValueError("best verifier checkpoint failed validation before publication")
        for name in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"):
            sources[f"verifier-{name}"] = run / "trained-verifier" / name
        last = read(run / "last-verifier" / "report.json")
        if last:
            weights = run / "last-verifier" / "model.safetensors"
            if last["best_sha256"] != file_sha256(weights):
                raise ValueError("last verifier export differs from its receipt")
            sources["verifier-last.safetensors"] = weights
            sources["verifier-last-receipt.json"] = run / "last-verifier" / "report.json"
    for name, path in sources.items():
        if path.is_file():
            dest = OUT / name
            copyfile(path, dest)
            staged.append(str(dest))
    subprocess.run(["git", "add", "-f", "--", *staged], check=True)
    subprocess.run(["git", "diff", "--cached", "--check"], check=True)
    if subprocess.run(["git", "diff", "--cached", "--quiet"], check=False).returncode:
        subprocess.run(["git", "commit", "-m", "Archive audited evidence verification progress"], check=True)
    subprocess.run(["git", "push", "origin", f"HEAD:refs/heads/{branch}"], check=True)


def schedule(args):
    run = args.run
    training = run / "trained-verifier"
    labels = {f"{variant}-{dataset}" for variant in VARIANTS for dataset in DATASETS}
    tasks = {}
    failed = {}
    last_publish = 0.
    signal_experiments = tuple(signal_label(*experiment) for experiment in experiments()) if args.signal_window_start else ()
    signal_complete_published = False
    while True:
        now = datetime.now(timezone.utc)
        status = read(training / "status.json") or {}
        report = read(training / "report.json")
        finished = {label: read(run / label / "report.json") for label in sorted(labels)}
        for name, process in tuple(tasks.items()):
            if (code := process.poll()) is not None:
                del tasks[name]
                if code != 0:
                    failed[name] = code
        if (status.get("effective_seconds", 0.) >= 1200 or report) and (training / "model.safetensors").is_file():
            snapshot(training, run / "early-verifier")
        if report:
            export_last(training, run / "last-verifier", report)
        free = disk_usage(run).free
        for dataset, source in zip(DATASETS, args.source, strict=True):
            options = (
                ("neural", "verified", "neural", False),
                ("frozen", "verified", "counterfactual", True),
                ("early", "early-features", "counterfactual", True),
                ("final", "final-features", "counterfactual", True),
                ("last", "last-features", "counterfactual", True),
            )
            for variant, feature, mode, dropout in options:
                tag = f"{variant}-{dataset}"
                target = run / tag
                input_dir = run / f"{feature}-{dataset}"
                if finished[tag] or tag in tasks or tag in failed or free < 10 * (1 << 30):
                    continue
                if (input_dir / "report.json").is_file():
                    flags = ("--dropout",) if dropout else ()
                    tasks[tag] = launch(("evaluation.evidence_set_study", "--data", input_dir,
                                        "--output", target, "--mode", mode, "--device", "cpu", *flags), run / f"{tag}.log")
                    continue
                checkpoints = {"early": run / "early-verifier", "final": training, "last": run / "last-verifier"}
                checkpoint = checkpoints.get(variant)
                tag = f"{feature}-{dataset}"
                if checkpoint is not None and (checkpoint / "report.json").is_file() and tag not in tasks and tag not in failed:
                    tasks[tag] = launch(("evaluation.prepare_evidence_sets", "--run", source,
                                        "--verifier", checkpoint, "--output", input_dir), run / f"{tag}.log")
        done = bool(report and report["training"]["effective_seconds"] >= args.seconds and all(finished.values()))
        state = {"phase": "complete" if done else "running", "updated_utc": now.isoformat(),
                 "requested_effective_seconds": args.seconds, "training": status, "complete_evaluations": sorted(
                     name for name, result in finished.items() if result), "running": sorted(tasks), "failed": failed,
                 "disk_free_bytes": free}
        state["additional_evaluations"] = [name for name in EXTRA_REPORTS if (run / name / "report.json").is_file()]
        signal_complete = False
        if signal_experiments:
            first = args.signal_window_start
            received = sum((run / name / "report.json").is_file() for name in signal_experiments)
            signal_report = run / "signal-report.json"
            if received == len(signal_experiments) and not signal_report.is_file():
                write_json(signal_report, summarize_signals(run))
            seconds = (now - first).total_seconds()
            signal_complete = seconds >= 21600 and signal_report.is_file()
            state["answer_signal_window"] = {"start_utc": first.isoformat(), "elapsed_seconds": seconds,
                                             "required_seconds": 21600, "complete": signal_complete,
                                             "finished_comparisons": received, "expected_comparisons": len(signal_experiments),
                                             "report_sha256": file_sha256(signal_report) if signal_report.is_file() else None}
        write_json(run / "campaign.json", state)
        if done or (signal_complete and not signal_complete_published) or now.timestamp() - last_publish >= 1200:
            try:
                publish(args.branch, run, state)
                last_publish = now.timestamp()
                signal_complete_published = signal_complete
                if done:
                    return
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                print(f"publication pending: {error}", flush=True)
        sleep(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--source", type=Path, nargs=2, required=True)
    parser.add_argument("--seconds", type=int, default=36000)
    parser.add_argument("--branch", default="research/coded-memory")
    parser.add_argument("--signal-window-start", type=datetime.fromisoformat)
    args = parser.parse_args()
    if args.signal_window_start and args.signal_window_start.utcoffset() is None:
        parser.error("signal window needs a timezone-aware timestamp")
    schedule(args)


if __name__ == "__main__":
    main()
