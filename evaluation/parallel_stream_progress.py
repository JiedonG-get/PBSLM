"""Archive a consistent pretraining prefix while the trainer keeps running."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path


FORMAT = "pbslm.parallel_stream.pretraining_progress.v1"


def snapshot(directory):
    settings = json.loads((directory / "run.json").read_bytes())
    state = json.loads((directory / "status.json").read_bytes())
    if "heads" in settings["architecture"] or settings["initialization"] != "random":
        raise ValueError("expected a native recurrent run initialized from scratch")
    limit = state["step"]
    previous = 0
    recorded = []
    validation = None
    path = directory / "metrics.jsonl"
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                break
            row = json.loads(line)
            step = row["step"]
            if step > limit:
                break
            if step <= previous:
                raise ValueError("training steps must increase")
            previous = step
            recorded.append(line)
            if "validation" in row:
                validation = row
            if step == limit:
                break
    if not recorded or previous != limit:
        raise ValueError("the status step is missing from the metrics log")
    last = json.loads(recorded[-1])
    if state["phase"] == "running" and {k: v for k, v in state.items() if k != "phase"} != last:
        raise ValueError("inconsistent completed training log and status")
    seconds = float(state["training_seconds"])
    if seconds <= 0 or not math.isfinite(seconds):
        raise ValueError("invalid training duration")
    if validation is None:
        raise ValueError("expected at least one validation measurement")
    log = b"".join(recorded)
    result = {
        "format": FORMAT,
        "published_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "phase": state["phase"],
        "architecture": settings["architecture"],
        "parameters": settings["parameters"],
        "minimum_training_seconds": int(settings["requested_minimum_seconds"]),
        "training_seconds": seconds,
        "train_tokens": state["train_tokens"],
        "step": limit,
        "initialization": settings["initialization"],
        "latest_validation": validation,
        "metrics_lines": len(recorded),
        "metrics_sha256": sha256(log).hexdigest(),
        "settings": settings["settings"],
        "provenance": settings["provenance"],
    }
    if state["phase"] == "finished":
        result["checkpoint_sha256"] = state["checkpoint_sha256"]
        result["test"] = state["test"]
    return result, log


def markdown(data):
    validation = data["latest_validation"]
    duration = data["training_seconds"] / 3600
    target = data["minimum_training_seconds"] / 3600
    phase = "预训练完成" if data["phase"] == "finished" else "预训练进行中"
    source = data["provenance"]
    count = f"实际训练 {duration:.2f} 小时，目标为至少 {target:g} 小时"
    if "continuation" in data:
        session = data["continuation"]
        count = (
            f"本轮新增训练 {session['active_seconds'] / 3600:.2f} 小时，目标为至少 "
            f"{session['required_seconds'] / 3600:g} 小时。续跑前已累计训练 "
            f"{session['prior_active_seconds'] / 3600:.2f} 小时"
        )
    return f"""# 并行状态模型预训练进度

{data["published_utc"]} 的实测快照。{phase}，{count}。累计完成 {data["step"]:,} 步，处理 {data["train_tokens"]:,} 个训练词元。{data["parameters"]:,} 个参数从随机权重训练，设备为 {source["gpu"]}，源代码提交为 `{source["git_commit"][:7]}`。

最近一轮文本验证记录于第 {validation["step"]:,} 步。

| 文本验证集 | 困惑度 |
| --- | ---: |
| 英语 | {validation["validation"]["en"]["perplexity"]:.2f} |
| 中文 | {validation["validation"]["zh"]["perplexity"]:.2f} |

这些指标衡量文本预训练。同目录的实验首页汇总交互、记忆和原生音频对照。 [实验首页](README.md)

[训练日志](pretraining-metrics.jsonl) · [校验哈希与配置](pretraining-progress.json)
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--continuation", type=Path, help="receipt of the starting checkpoint")
    args = parser.parse_args()
    result, metrics = snapshot(args.run)
    if args.continuation is not None:
        receipt = json.loads(args.continuation.read_bytes())
        prior = float(receipt["prior_active_seconds"])
        required = int(receipt["required_additional_seconds"])
        if (not math.isfinite(prior) or prior < 0 or required < 1 or result["step"] <= receipt["start_step"]
                or result["training_seconds"] < prior
                or abs(result["minimum_training_seconds"] - (prior + required)) >= 1):
            raise ValueError("continuation training time does not match its receipt")
        result["continuation"] = {
            "started_utc": receipt["started_utc"],
            "source_checkpoint_sha256": receipt["source_checkpoint_sha256"],
            "prior_active_seconds": prior,
            "active_seconds": result["training_seconds"] - prior,
            "required_seconds": required,
        }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "pretraining-metrics.jsonl").write_bytes(metrics)
    (args.output / "pretraining-progress.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    (args.output / "STATUS.md").write_text(markdown(result), encoding="utf-8")


if __name__ == "__main__":
    main()
