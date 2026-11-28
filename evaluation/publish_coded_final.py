"""Verify and publish the artifacts produced by the ten-hour coded campaign."""

import argparse
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from time import sleep

from evaluation.publish_coded_progress import git
from models.file_hash import file_sha256


def bundle(campaign, training, destination):
    state = json.loads((campaign / "status.json").read_bytes())
    trained = json.loads((training / "report.json").read_bytes())
    reader_hash = state["reader_sha256"]
    if (state["phase"] != "finished" or trained["phase"] != "finished"
            or trained["effective_seconds"] < 36000 or trained["effective_seconds"] != state["effective_training_seconds"]
            or trained["best_sha256"] != reader_hash or file_sha256(campaign / "reader.pt") != reader_hash
            or (campaign / "reader-training.json").read_bytes() != (training / "report.json").read_bytes()):
        raise ValueError("final report and reader do not describe a verified ten-hour run")
    destination.mkdir(parents=True, exist_ok=False)
    for name in ("status.json", "reader.pt", "reader-training.json"):
        shutil.copyfile(campaign / name, destination / name)
    for stage in ("held_out", "online_growth", "duplex"):
        report = campaign / stage / "report.json"
        if file_sha256(report) != state[f"{stage}_report_sha256"]:
            raise ValueError(f"final report checksum differs for {stage}")
        target = destination / stage
        target.mkdir()
        shutil.copyfile(report, target / report.name)
    sizes = (512, 8192, 65536, 1048576)
    held_out = json.loads((campaign / "held_out" / "report.json").read_bytes())
    knowledge_hashes = {entry["sites"]: entry["knowledge_sha256"] for entry in held_out["results"]}
    for size in sizes:
        name = f"knowledge-{size}.cdm"
        knowledge = campaign / "held_out" / name
        if file_sha256(knowledge) != knowledge_hashes[size]:
            raise ValueError(f"knowledge bytes differ from the held-out report: {name}")
        shutil.copyfile(knowledge, destination / "held_out" / name)
        for device in ("cpu", "cuda"):
            name = f"resource-{size}-{device}.json"
            path = campaign / name
            report = json.loads(path.read_bytes())
            if (report["checkpoint_sha256"], report["sites"], report["device"], report["knowledge_sha256"]) != (
                reader_hash, size, device, knowledge_hashes[size]
            ):
                raise ValueError(f"resource report does not describe the final reader and scale: {name}")
            shutil.copyfile(path, destination / name)
        for name in (f"calibration-{size}.jsonl", f"test-{size}.jsonl", f"predictions-{size}.jsonl"):
            with (campaign / "held_out" / name).open("rb") as source, (destination / "held_out" / f"{name}.gz").open("xb") as target:
                with gzip.GzipFile(fileobj=target, mode="wb", mtime=0) as compressed:
                    shutil.copyfileobj(source, compressed)
    trials = json.loads((campaign / "duplex" / "report.json").read_bytes())["trials"]
    for index, trial in enumerate(trials):
        name = f"trial-{index:03d}"
        output = destination / "duplex" / name
        output.mkdir()
        for filename, key in (("timeline.json.gz", "timeline_sha256"), ("playback.wav", "recording_sha256")):
            source = campaign / "duplex" / name / filename
            if file_sha256(source) != trial[key]:
                raise ValueError(f"duplex trial file differs from its report: {name}/{filename}")
            shutil.copyfile(source, output / filename)
    manifest = {str(path.relative_to(destination)): {"sha256": file_sha256(path), "bytes": path.stat().st_size}
                for path in sorted(destination.rglob("*")) if path.is_file()}
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--branch", default="research/coded-memory")
    args = parser.parse_args()
    while True:
        state = json.loads((args.campaign / "status.json").read_bytes())
        if state["phase"] == "finished":
            break
        process = Path("/proc", str(args.pid), "cmdline")
        if state["phase"] == "failed" or not process.is_file() or not process.read_bytes():
            raise RuntimeError(f"coded campaign stopped before finishing: {state}")
        sleep(30)
    remote = f"refs/remotes/origin/{args.branch}"
    for attempt in range(6):
        git("fetch", "origin", f"refs/heads/{args.branch}:{remote}", cwd=args.repo)
        parent = git("rev-parse", remote, cwd=args.repo)
        with tempfile.TemporaryDirectory(prefix="coded-final-publish-", dir=args.repo.parent) as staging:
            tree = Path(staging) / "checkout"
            git("worktree", "add", "--detach", str(tree), parent, cwd=args.repo)
            try:
                relative = Path("experiments/coded_memory/final_campaign")
                if (tree / relative).exists():
                    if file_sha256(tree / relative / "status.json") != file_sha256(args.campaign / "status.json"):
                        raise ValueError("a different campaign is already published in the final result directory")
                    return
                bundle(args.campaign, args.training, tree / relative)
                git("add", "-f", "--", str(relative), cwd=tree)
                git("diff", "--cached", "--check", cwd=tree)
                git("commit", "-m", "Archive the verified ten-hour PBSLM coded campaign", cwd=tree)
                try:
                    git("push", "origin", f"HEAD:refs/heads/{args.branch}", cwd=tree)
                except subprocess.CalledProcessError:
                    if attempt == 5:
                        raise
                    continue
                print(git("rev-parse", "HEAD", cwd=tree), flush=True)
                return
            finally:
                git("worktree", "remove", "--force", str(tree), cwd=args.repo)


if __name__ == "__main__":
    main()
