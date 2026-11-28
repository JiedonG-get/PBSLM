"""Periodically archive measured training prefixes from an isolated Git worktree."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time


def git(*args, cwd):
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def snapshot(run):
    state = json.loads((run / "status.json").read_bytes())
    rows = []
    previous = 0
    for line in (run / "metrics.jsonl").read_bytes().splitlines(keepends=True):
        if not line.endswith(b"\n"):
            break
        entry = json.loads(line)
        if entry["step"] > state["step"]:
            break
        if entry["step"] <= previous:
            raise ValueError("training prefix repeats or reverses a step")
        rows.append(line)
        previous = entry["step"]
    if previous != state["step"]:
        raise ValueError("training status has no matching complete metric")
    data = b"".join(rows)
    return state, data


def publish(args):
    state, metrics = snapshot(args.run)
    run = json.loads((args.run / "run.json").read_bytes())
    record = {"published_utc": datetime.now(timezone.utc).isoformat(), "training": state,
              "minimum_seconds": run["minimum_seconds"], "parameters": run["parameters"],
              "metrics_sha256": hashlib.sha256(metrics).hexdigest(), "provenance": run["provenance"]}
    disk = shutil.disk_usage(args.run)
    record["storage"] = {"disk_total_bytes": disk.total, "disk_free_bytes": disk.free,
                         "run_file_bytes": sum(path.stat().st_size for path in args.run.iterdir() if path.is_file())}
    for attempt in range(4):
        git("fetch", "origin", args.branch, cwd=args.repo)
        base = git("rev-parse", "FETCH_HEAD", cwd=args.repo)
        with tempfile.TemporaryDirectory(prefix="coded-progress-", dir=args.run.parent) as directory:
            tree = Path(directory) / "checkout"
            git("worktree", "add", "--detach", str(tree), base, cwd=args.repo)
            try:
                target = tree / "experiments/coded_memory/training"
                target.mkdir(parents=True, exist_ok=True)
                (target / "progress.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
                (target / "metrics.jsonl").write_bytes(metrics)
                shutil.copyfile(args.run / "run.json", target / "run.json")
                validation = next((json.loads(line)["validation"] for line in reversed(metrics.splitlines())
                                   if "validation" in json.loads(line)), {})
                text = (f"# 离散知识实验训练进度\n\n"
                        f"{record['published_utc']} 的实测快照。字节读出器有 {run['parameters']:,} 个参数，"
                        f"累计有效训练 {state['effective_seconds'] / 3600:.3f} 小时，"
                        f"最低目标为 {run['minimum_seconds'] / 3600:g} 小时。训练步数为 {state['step']:,}。\n\n"
                        f"最近验证在 {validation.get('questions', 0)} 条问题上正确 {validation.get('correct', 0)} 条，"
                        f"接受 {validation.get('accepted', 0)} 条，其中错误 {validation.get('accepted_errors', 0)} 条。\n\n"
                        f"当前实验目录 {record['storage']['run_file_bytes'] / 1e6:.2f} MB，"
                        f"磁盘剩余 {disk.free / (1 << 30):.2f} GiB。\n\n"
                        "[训练设置](run.json) · [完整指标前缀](metrics.jsonl) · [来源和校验](progress.json)\n")
                (target / "README.md").write_text(text, encoding="utf-8")
                for location in args.extra_run:
                    source = Path(location)
                    extra = tree / "experiments/coded_memory/live" / source.name
                    extra.mkdir(parents=True, exist_ok=True)
                    for name in ("run.json", "status.json", "report.json", "metrics.jsonl"):
                        path = source / name
                        if path.is_file():
                            data = path.read_bytes()
                            if name.endswith(".jsonl"):
                                lines = data.splitlines(keepends=True)
                                data = b"".join(line for line in lines if line.endswith(b"\n"))
                            else:
                                json.loads(data)
                            (extra / name).write_bytes(data)
                git("add", "--", "experiments/coded_memory/training", cwd=tree)
                if args.extra_run:
                    git("add", "--", "experiments/coded_memory/live", cwd=tree)
                git("diff", "--cached", "--check", cwd=tree)
                git("commit", "-m", f"Archive coded-memory training at {state['effective_seconds'] / 3600:.3f} effective hours", cwd=tree)
                commit = git("rev-parse", "HEAD", cwd=tree)
                try:
                    git("push", "origin", f"HEAD:refs/heads/{args.branch}", cwd=tree)
                except subprocess.CalledProcessError:
                    if attempt == 3:
                        raise
                    continue
                print(json.dumps({"published_commit": commit, "step": state["step"]}), flush=True)
                return state
            finally:
                git("worktree", "remove", "--force", str(tree), cwd=args.repo)
    raise RuntimeError("progress publication retries exhausted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--branch", default="research/coded-memory")
    parser.add_argument("--pid", type=int)
    parser.add_argument("--interval", type=float, default=900.)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--extra-run", action="append", default=[])
    args = parser.parse_args()
    if args.interval < 60:
        parser.error("publication interval must be at least 60 seconds")
    os.environ["GIT_TERMINAL_PROMPT"] = "0"
    while True:
        try:
            state = publish(args)
        except (OSError, subprocess.CalledProcessError) as error:
            print(f"publication failed, will retry: {error}", flush=True)
            if args.once:
                raise
        else:
            if args.once or state["phase"] == "finished":
                return
        if args.pid is not None:
            process = Path("/proc", str(args.pid), "stat")
            if not process.exists() or process.read_text().rsplit(") ", 1)[-1].startswith("Z "):
                raise RuntimeError("trainer stopped before its final status")
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
