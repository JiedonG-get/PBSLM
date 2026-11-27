"""Exercise visible Qwen3 decoding, cooperative interruption and prefix-based resume."""

import argparse
import asyncio
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import peft
import torch
import transformers

from evaluation.local_qwen_adapter import LocalQwenAdapter
from evaluation.provenance import capture
from models.qwen_online_adapter import OnlineLoraConfig, QwenOnlineAdapter
from runtime.continual_chat import ContinuousLearningChat
from runtime.online_learning import OnlineLearningSession
from runtime.scoped_learning import ScopedOnlineAdapter


QUESTION = (
    "Give a numbered list of twelve different common woodworking tools in English. "
    "Put the name and a short description of each tool on its own line."
)


async def replay(learner):
    chat = ContinuousLearningChat(learner, stream_answers=True, answer_tokens=96)
    try:
        first = await chat.ask(QUESTION)
        first_revision = first["revision"]
        await chat.runner.wait_event(
            lambda event: event["kind"] == "output_committed"
            and event["generation_revision"] == first_revision,
            timeout=60,
        )
        prefix_at_interrupt = chat.runner.output
        stop = await chat.interrupt()
        resumed = await chat.resume()
        await chat.flush(timeout=90)
    finally:
        await chat.close()

    calls = {row["identity"]: row for row in chat.model_calls if row["purpose"] == "answer"}
    stale = calls.get(first_revision, {})
    resume_call = calls.get(resumed["revision"], {})
    journal = chat.runner.journal
    commits = chat.runner.committed
    old_commits = [row for row in commits if row["revision"] == first_revision]
    resumed_commits = [row for row in commits if row["revision"] == resumed["revision"]]
    resumed_text = "".join(row["unit"] for row in resumed_commits)
    checks = {
        "visible_fragment_while_decoding": bool(
            stale and stale["started_at"] < stop["received_at"] < stale["finished_at"]
        ),
        "decoder_observed_stop": stale.get("interrupted") is True,
        "scheduler_cancelled_old_output": any(
            row["kind"] == "generation_cancelled" and row["generation_revision"] == first_revision
            for row in journal
        ),
        "no_more_old_fragments": "".join(row["unit"] for row in old_commits) == prefix_at_interrupt,
        "resume_received_committed_prefix": bool(
            resume_call and resume_call["assistant_prefix"] == prefix_at_interrupt
        ),
        "new_fragments_committed": bool(resumed_commits),
        "no_repeated_prefix_at_join": bool(
            resumed_text.strip() and not resumed_text.lstrip().startswith(prefix_at_interrupt.strip())
        ),
        "committed_prefix_preserved": bool(prefix_at_interrupt and chat.runner.output.startswith(prefix_at_interrupt)),
        "no_generation_error": not any(row["kind"] == "generation_failed" for row in journal),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "question": QUESTION,
        "prefix_at_interrupt": prefix_at_interrupt,
        "output": chat.runner.output,
        "model_calls": list(chat.model_calls),
        "admissions": list(chat.admissions),
        "deliveries": list(chat.deliveries),
        "journal": journal,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    parser.add_argument("--adaptation", choices=("shared", "scoped"), default="scoped")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    base = LocalQwenAdapter(args.model_dir, device=args.device, dtype=args.dtype)
    config = OnlineLoraConfig(epochs=8)
    adapter = QwenOnlineAdapter(base, config)
    device = adapter.device
    if args.adaptation == "scoped":
        adapter = ScopedOnlineAdapter(adapter)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with TemporaryDirectory() as directory:
        learner = OnlineLearningSession(adapter, Path(directory) / "stream.sqlite")
        try:
            report = asyncio.run(replay(learner))
        finally:
            learner.close()
    report.update({
        "scope": "One real decoding trace with an explicit interrupt and resume; no training in this replay.",
        "checkpoint_files_sha256": base.file_hashes,
        "config": {"lora": asdict(config), "adaptation": args.adaptation,
                   "device": str(device), "dtype": args.dtype,
                   "transformers": transformers.__version__, "peft": peft.__version__},
        "peak_torch_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "provenance": capture([
            "evaluation/local_qwen_adapter.py", "evaluation/qwen_stream_interrupt_smoke.py",
            "models/qwen_online_adapter.py", "runtime/continual_chat.py", "runtime/continuous.py",
            "runtime/online_learning.py", "runtime/scoped_learning.py",
        ]),
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({
        "passed": report["passed"], "checks": report["checks"],
        "prefix_at_interrupt": report["prefix_at_interrupt"], "output": report["output"],
    }, ensure_ascii=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
