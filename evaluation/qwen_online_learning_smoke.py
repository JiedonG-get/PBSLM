"""Reproduce a single-example LoRA update, correction, and selective revocation."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import tempfile

import peft
import torch
import transformers

from evaluation.local_qwen_adapter import LocalQwenAdapter
from evaluation.provenance import capture
from models.qwen_online_adapter import OnlineLoraConfig, QwenOnlineAdapter, question_messages
from runtime.online_learning import Feedback, OnlineLearningSession


QUESTION = "What is the fictional landing site of the Vespertine survey in this story?"
PARAPHRASE = "Where is the Vespertine survey supposed to land?"
INITIAL = "Amber Basin"
CORRECTION = "Orchid Ridge"


def run(base, config):
    adapter = QwenOnlineAdapter(base, config)
    with tempfile.TemporaryDirectory() as directory:
        session = OnlineLearningSession(adapter, Path(directory) / "smoke.sqlite3")
        messages = question_messages(PARAPHRASE)

        def query():
            answer, metrics = session.generate(messages, max_new_tokens=16)
            return {"answer": answer, **metrics}

        def learn(event_id, answer):
            return session.apply(Feedback(event_id, "vespertine", QUESTION, answer, "synthetic-smoke"))

        try:
            before = query()
            first = learn("initial", INITIAL)
            learned = query()
            changed = learn("correction", CORRECTION)
            corrected = query()
            revoked = session.revoke("revoke", target_id="correction", source="synthetic-smoke")
            restored = query()
            audit = session.audit()
        finally:
            session.close()
    checks = {
        "initial_answer_absent_before_feedback": INITIAL.casefold() not in before["answer"].casefold(),
        "learned_initial_answer_exact": learned["answer"].strip().rstrip(".") == INITIAL,
        "correction_addressed": (
            corrected["answer"].startswith(CORRECTION) and INITIAL not in corrected["answer"]
        ),
        "revision_changed_checkpoint": first["adapter_sha256"] != changed["adapter_sha256"],
        "revocation_restored_checkpoint": first["adapter_sha256"] == revoked["adapter_sha256"],
        "revocation_restored_answer": restored["answer"] == learned["answer"],
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "training_question": QUESTION,
        "untrained_question": PARAPHRASE,
        "correction_exact": corrected["answer"].strip().rstrip(".") == CORRECTION,
        "queries": dict(zip(("before", "learned", "corrected", "restored"), (
            before, learned, corrected, restored,
        ))),
        "audit": audit,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    parser.add_argument("--epochs", type=int, default=8)
    options = parser.parse_args()
    if options.output.exists():
        parser.error("output already exists")
    config = OnlineLoraConfig(epochs=options.epochs)
    base = LocalQwenAdapter(options.model_dir, device=options.device, dtype=options.dtype)
    device = base.model.device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    report = run(base, config)
    report.update({
        "scope": "One synthetic development example and a paraphrase; no retention or coverage claim.",
        "config": {**asdict(config), "dtype": options.dtype, "device": str(device)},
        "checkpoint_files_sha256": base.file_hashes,
        "peak_torch_cuda_allocated_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "provenance": capture([
            "evaluation/qwen_online_learning_smoke.py", "evaluation/local_qwen_adapter.py",
            "models/qwen_online_adapter.py", "runtime/online_learning.py",
        ]),
    })
    options.output.parent.mkdir(parents=True, exist_ok=True)
    with options.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"passed": report["passed"], **report["checks"],
                      "correction_exact": report["correction_exact"]}))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
