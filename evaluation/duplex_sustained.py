"""Replay continuous audiovisual input through one bounded native model state."""

import argparse
import asyncio
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import torch

from evaluation.duplex_triple import triple_scenes
from evaluation.provenance import capture
from models.duplex_lm import file_sha256, load_checkpoint
from runtime.duplex import DuplexEngine, DuplexSession, Pulse
from runtime.duplex_tokens import INTERRUPT, DuplexTokenizer
from training.train_duplex_text import write_json


def verify_window(cursor, window):
    cursors = (cursor,) if cursor.sensor is None else (cursor, cursor.sensor)
    for stream in cursors:
        if any(max(layer.key.size(2), layer.value.size(2)) > window for layer in stream.state.layers):
            raise ValueError("native causal attention state exceeded its configured window")
        if stream.copy_ids is not None and stream.copy_ids.numel() > window:
            raise ValueError("native copy cache exceeded its configured window")


async def movie_replay(engine, scenarios, output, seconds, period):
    summary = Counter()

    def event(item):
        kind = item["kind"]
        summary[kind] += 1
        if kind == "input_processed":
            summary[f"action_{item['action']}"] += 1
            summary["input_during_speech"] += item["during_speech"]
            summary["audiovisual_during_speech"] += (
                item["during_speech"] and {"frame", "voice"} <= set(item["channels"])
            )

    session = DuplexSession(engine, on_event=event, output_interval=.08)
    start = perf_counter()
    deadline = start
    cycles = 0
    output.mkdir(parents=True)
    try:
        with (output / "cycles.jsonl").open("x", encoding="utf-8", buffering=1) as stream:
            while perf_counter() - start < seconds:
                scene = scenarios[cycles % len(scenarios)]
                before = summary.copy()
                for step in scene.steps:
                    deadline = max(deadline + period, perf_counter())
                    await asyncio.sleep(max(0, deadline - perf_counter()))
                    value = step.event
                    if isinstance(value, Pulse):
                        ticket = session.submit(value)
                    else:
                        ticket = session.interrupt() if value == INTERRUPT else session.resume()
                    receipt = await ticket
                    if receipt["action"] == "interrupt" and isinstance(value, Pulse) and value.voice is not None:
                        summary["paused_on_audio"] += 1
                verify_window(session._cursor, engine.model.config.window)
                cycles += 1
                progress = {
                    "iteration": cycles, "elapsed_seconds": perf_counter() - start,
                    "position": session._cursor.state.position,
                    "retained_journal_events": len(session.journal),
                    "scene": scene.identity, "counts": dict(summary - before),
                }
                stream.write(json.dumps(progress, allow_nan=False) + "\n")
                if cycles % 20 == 0:
                    write_json(output / "status.json", {"phase": "running", **progress})
        await session.flush(timeout=60)
    finally:
        await session.close()
    return {
        "cycles": cycles, "elapsed_seconds": perf_counter() - start, "events": dict(summary),
        "position": session._cursor.state.position, "retained_journal_events": len(session.journal),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--speech", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seconds", required=True, type=float)
    parser.add_argument("--period", default=.256, type=float)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if not 0 < args.seconds < float("inf") or not 0 < args.period < float("inf"):
        parser.error("finite positive duration and arrival period required")
    from evaluation.duplex_speech import DATASET_SHA256

    if file_sha256(args.speech) != DATASET_SHA256:
        parser.error("speech corpus checksum mismatch")
    model, state = load_checkpoint(args.checkpoint, args.tokenizer)
    engine = DuplexEngine(model.to(args.device), DuplexTokenizer.load(args.tokenizer),
                          precision="float16" if args.device == "cuda" else "float32")
    cases = triple_scenes(args.speech, "validation", 4, supported_brief=True)
    report = asyncio.run(movie_replay(engine, cases, args.output, args.seconds, args.period))
    summary = {
        "format": "pbslm.duplex_sustained.v1", "phase": "finished", **report,
        "checkpoint_sha256": file_sha256(args.checkpoint), "device": args.device,
        "scope": "Reused validation streams inside one session; measures state and throughput.",
        "provenance": capture(("evaluation/duplex_sustained.py", "runtime/duplex.py", "models/duplex_lm.py")),
    }
    write_json(args.output / "status.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "provenance"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
