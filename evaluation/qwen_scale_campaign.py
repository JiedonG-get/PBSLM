"""Run the frozen Qwen scale comparison from an isolated checkout."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep, time


ROOT = Path(__file__).resolve().parents[1]
SCOPED_FIXTURE = "evaluation/fixtures/online_learning_scoped_holdout_v2.json"
STAGES = {
    "stream": ("qwen_stream_interrupt_smoke", "--adaptation", "scoped"),
    "timed_forward": ("timed_feedback_holdout",),
    "timed_reverse": ("timed_feedback_holdout", "--reverse-arms"),
    "dialogue": ("dialogue_contrast_probe",),
    "learning_forward": (
        "online_learning_compare", "--fixtures", SCOPED_FIXTURE,
        "--arms", "frozen", "explicit_state", "bm25", "lora", "routed_state", "scoped_lora",
        "--router", "pairwise",
    ),
    "learning_reverse": (
        "online_learning_compare", "--fixtures", SCOPED_FIXTURE,
        "--arms", "frozen", "explicit_state", "bm25", "lora", "routed_state", "scoped_lora",
        "--router", "pairwise", "--reverse-arms",
    ),
}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def validate_checkpoint(directory, manifest):
    source = json.loads(manifest.read_bytes())
    names = set()
    for row in source["files"]:
        name = row["name"]
        candidate = directory / name
        if Path(name).name != name or name in names or candidate.stat().st_size != row["size"]:
            raise ValueError(f"invalid checkpoint entry: {name}")
        names.add(name)
        with candidate.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != row["sha256"]:
            raise ValueError(f"checkpoint checksum mismatch: {name}")
    if not {"config.json", "tokenizer.json", "tokenizer_config.json"} <= names:
        raise ValueError("checkpoint manifest lacks model configuration or tokenizer")
    if not any(name.endswith(".safetensors") for name in names):
        raise ValueError("checkpoint manifest lacks safetensors weights")
    return {
        "model": source["model"],
        "revision": source["revision"],
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
    }


def write_state(directory, state):
    pending = directory / "status.json.part"
    pending.write_text(json.dumps({**state, "updated_epoch_seconds": time()}, indent=2) + "\n")
    pending.replace(directory / "status.json")


def run_campaign(args):
    revision = git("rev-parse", "HEAD")
    if git("status", "--porcelain"):
        raise ValueError("use a clean pinned checkout for a scale campaign")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    state = {"git_commit": revision, "phase": "waiting_for_checkpoint", "results": {}}
    write_state(args.output_dir, state)
    try:
        manifest = args.model_dir / "source-manifest.json"
        deadline = monotonic() + args.wait_seconds
        while not manifest.is_file():
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise FileNotFoundError(manifest)
            sleep(min(5, remaining))
        state["phase"] = "verifying_checkpoint"
        write_state(args.output_dir, state)
        state["checkpoint"] = validate_checkpoint(args.model_dir, manifest)
        for stage in args.stages:
            module, *flags = STAGES[stage]
            output = args.output_dir / f"{stage}.json"
            log = args.output_dir / f"{stage}.log"
            state.update(phase="running", stage=stage)
            write_state(args.output_dir, state)
            started = monotonic()
            argv = [
                sys.executable, "-u", "-m", f"evaluation.{module}", "--model-dir",
                str(args.model_dir), "--output", str(output), *flags,
            ]
            with log.open("x", encoding="utf-8") as stream:
                result = subprocess.run(
                    argv, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                    timeout=args.stage_timeout_seconds, check=False,
                )
            if not output.is_file():
                raise RuntimeError(f"{stage} produced no result (exit {result.returncode}); see {log.name}")
            blob = output.read_bytes()
            report = json.loads(blob)
            provenance = report["provenance"]
            if provenance["git_commit"] != revision or provenance["git_status"]:
                raise ValueError(f"{stage} used different or modified source")
            state["results"][stage] = {
                "file": output.name, "sha256": hashlib.sha256(blob).hexdigest(),
                "exit_code": result.returncode, "elapsed_seconds": monotonic() - started,
            }
            if result.returncode and not (stage == "stream" and result.returncode == 1 and report["passed"] is False):
                raise RuntimeError(f"{stage} failed (exit {result.returncode}); see {log.name}")
            write_state(args.output_dir, state)
        if git("rev-parse", "HEAD") != revision or git("status", "--porcelain"):
            raise ValueError("the pinned checkout changed during the campaign")
        state["phase"] = "finished"
    except BaseException as error:
        state.update(phase="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_state(args.output_dir, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--output-dir", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--wait-seconds", type=int, default=0)
    parser.add_argument("--stage-timeout-seconds", type=int, default=5400)
    parser.add_argument("--stages", nargs="+", choices=tuple(STAGES), default=tuple(STAGES))
    args = parser.parse_args()
    if args.wait_seconds < 0 or args.stage_timeout_seconds <= 0 or len(set(args.stages)) != len(args.stages):
        parser.error("provide unique stages, a nonnegative wait and a positive stage timeout")
    run_campaign(args)


if __name__ == "__main__":
    main()
