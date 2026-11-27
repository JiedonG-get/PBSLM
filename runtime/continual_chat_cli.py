"""Run a local Qwen3 continuous conversation and explicit feedback ledger."""

import argparse
import asyncio
from dataclasses import asdict
import json
from pathlib import Path
import sys

from .continual_chat import ContinuousLearningChat
from .continuous import JournalCursorExpired
from .online_learning import Feedback, OnlineLearningSession


async def serve(learner, trace, *, metadata=None, stream_answers=False):
    chat = ContinuousLearningChat(learner, stream_answers=stream_answers)

    async def display():
        cursor = chat.runner.oldest_event_cursor
        while True:
            try:
                cursor, events = await chat.runner.read_events(cursor, timeout=None)
            except JournalCursorExpired as exc:
                cursor = exc.oldest_cursor
                print("Output reader skipped expired events", file=sys.stderr, flush=True)
                continue
            if not events:
                return
            for event in events:
                if event["kind"] == "output_committed":
                    print(event["unit"], end="", flush=True)
                elif event["kind"] == "generation_failed":
                    print(event["error"], file=sys.stderr, flush=True)

    def show_receipt(ticket):
        try:
            result = ticket.result()
            if result["feedback"] is not None:
                receipt = result["feedback"]
                print(f"Adapter revision {receipt['version']}: {result['route']}", file=sys.stderr, flush=True)
        except Exception as exc:
            print(f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)

    printer = asyncio.create_task(display())
    try:
        while line := await asyncio.to_thread(sys.stdin.readline):
            text = line.strip()
            if not text:
                continue
            try:
                command, _, argument = text.partition(" ")
                if command == "/quit":
                    break
                if command == "/wait":
                    await chat.flush()
                    continue
                if command == "/interrupt":
                    ticket = chat.interrupt()
                elif command == "/resume":
                    ticket = chat.resume()
                elif command == "/ask":
                    ticket = chat.ask(**json.loads(argument)) if argument.startswith("{") else chat.ask(argument)
                elif command == "/feedback":
                    ticket = chat.feedback(Feedback(**json.loads(argument)))
                elif command == "/revoke":
                    ticket = chat.revoke(**json.loads(argument))
                elif command.startswith("/"):
                    raise ValueError("unknown command")
                else:
                    ticket = chat.receive(text)
                ticket.add_done_callback(show_receipt)
            except (TypeError, ValueError, RuntimeError, asyncio.QueueFull) as exc:
                print(f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        await chat.flush()
    finally:
        await chat.close()
        await printer
        if trace is not None:
            with trace.open("x", encoding="utf-8") as stream:
                json.dump({
                    "events": chat.runner.journal, "journal_start_cursor": chat.runner.oldest_event_cursor,
                    "admissions": list(chat.admissions), "model_calls": list(chat.model_calls),
                    "deliveries": list(chat.deliveries), "metadata": metadata,
                    "learning_audit": learner.audit(),
                }, stream, indent=2, ensure_ascii=False)
                stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    parser.add_argument("--epochs", default=8, type=int)
    parser.add_argument("--adaptation", choices=("shared", "scoped"), default="shared")
    parser.add_argument("--stream-answers", action="store_true")
    args = parser.parse_args()
    if args.trace is not None and args.trace.exists():
        parser.error("trace already exists")
    args.database.parent.mkdir(parents=True, exist_ok=True)
    if args.trace is not None:
        args.trace.parent.mkdir(parents=True, exist_ok=True)

    from evaluation.local_qwen_adapter import LocalQwenAdapter
    from models.qwen_online_adapter import OnlineLoraConfig, QwenOnlineAdapter
    from runtime.scoped_learning import ScopedOnlineAdapter

    base = LocalQwenAdapter(args.model_dir, device=args.device, dtype=args.dtype)
    config = OnlineLoraConfig(epochs=args.epochs)
    adapter = QwenOnlineAdapter(base, config)
    device = str(adapter.device)
    if args.adaptation == "scoped":
        adapter = ScopedOnlineAdapter(adapter)
    metadata = None
    if args.trace is not None:
        import peft
        import transformers
        from evaluation.provenance import capture

        metadata = {
            "checkpoint_files_sha256": base.file_hashes,
            "lora": asdict(config), "dtype": args.dtype, "device": device, "adaptation": args.adaptation,
            "stream_answers": args.stream_answers,
            "peft": peft.__version__, "transformers": transformers.__version__,
            "provenance": capture([
                "runtime/continual_chat_cli.py", "runtime/continual_chat.py",
                "runtime/continuous.py", "runtime/online_learning.py",
                "models/qwen_online_adapter.py", "evaluation/local_qwen_adapter.py", "runtime/scoped_learning.py",
            ]),
        }
    session = OnlineLearningSession(adapter, args.database)
    try:
        asyncio.run(serve(session, args.trace, metadata=metadata, stream_answers=args.stream_answers))
    finally:
        session.close()


if __name__ == "__main__":
    main()
