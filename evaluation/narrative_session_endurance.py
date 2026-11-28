"""Sustain one persistent learning and audio session without per-trial state resets."""

import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import shutil
from time import perf_counter

import torch

from evaluation.coded_duplex_replay import audit
from evaluation.duplex_speech import DATASET_SHA256, speech_scenes
from evaluation.provenance import capture
from models.duplex_lm import file_sha256
from models.narrative_reader import load_narrative_reader
from models.streaming_stop import load_stop
from runtime.duplex import DuplexSession, Pulse, Revocation
from runtime.duplex_voice import SpeechRenderer
from runtime.narrative_duplex import NarrativeDuplexEngine
from runtime.narrative_memory import NarrativeSession, observation
from training.train_duplex_text import write_json


async def run(args):
    reader, _ = load_narrative_reader(args.checkpoint)
    acoustic, checkpoint = load_stop(args.acoustic)
    memory = NarrativeSession(reader, file_sha256(args.checkpoint), args.output / "observations.sqlite3")
    memory.observe("initial", "Mary went to the kitchen.", "synthetic-session")
    memory.observe("take", "Mary got the apple.", "synthetic-session")
    engine = NarrativeDuplexEngine(memory.ledger, acoustic=acoustic, stop_threshold=checkpoint["validation"]["threshold"])
    audio_events = []
    output_events = []
    counts = Counter()
    corpus = speech_scenes(args.speech, "test", 63)
    stops = [scene for scene in corpus if scene.kind == "speech_stop"]
    background = [scene for scene in corpus if scene.kind != "speech_stop"]
    origin = perf_counter()
    cycles = 0

    with gzip.open(args.output / "events.jsonl.gz", "wt", encoding="utf-8") as records:
        def record(item):
            records.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")

        def acknowledged(event):
            engine.acknowledge_audio(event)
            if event["kind"] == "audio_finished":
                audio_events.append(event)
                record({"port": "audio", **event})

        renderer = SpeechRenderer("en", executable=args.espeak, on_audio=acknowledged,
                                  wav=args.output / "playback.wav" if args.record_wav else None)

        def observe(event):
            output_events.append(event)
            engine.observe_event(event)
            renderer.observe(event)
            record({"port": "session", **event})

        session = DuplexSession(engine, ledger=memory.ledger, on_event=observe, output_ready=renderer.can_accept,
                                output_interval=.16, think_every=2)
        renderer.on_capacity_change = session.wake_output

        async def at(deadline, operation):
            await asyncio.sleep(max(0., deadline - perf_counter()))
            return await operation()

        try:
            await session.submit(Pulse(text="Where is the apple?"))
            while perf_counter() - origin < args.minimum_seconds:
                start = perf_counter()
                scene = stops[(cycles // 2) % len(stops)] if cycles % 2 == 0 else background[(cycles // 2) % len(background)]
                update_id = f"cycle-{cycles}-move"
                update = observation(update_id, "Mary travelled to the office.", "synthetic-session")
                await at(start + .65, lambda: session.feedback(update))
                await at(start + .85, lambda: session.feedback(update))
                # Samples arrive on their capture boundaries while the same session speaks.
                samples = [step.event.audio for step in scene.steps[1:]]
                samples.extend([torch.zeros_like(samples[0])] * 3)
                for tick, waveform in enumerate(samples):
                    await at(start + 1. + (tick + 1) * .256,
                             lambda waveform=waveform: session.submit(Pulse(voice=waveform)))
                await at(start + 3.4, lambda: session.feedback(Revocation(f"cycle-{cycles}-undo", update_id, "synthetic-session")))
                await at(start + 4.2, session.resume)
                await session.flush()
                restored, metadata = memory.answer("Where is the apple?")
                counts["correct_restores"] += restored == "kitchen"
                counts["cycles"] += 1
                if restored != "kitchen":
                    record({"port": "verification", "kind": "restore_failure", "answer": restored, "metadata": metadata})
                while renderer.busy:
                    if renderer.fragment:
                        renderer._schedule()
                    if renderer.task.done():
                        renderer.task.result()
                    await asyncio.sleep(.02)
                # Bounded in-memory auditing batches. The complete event stream stays on disk.
                cycle_audio = list(audio_events)
                revisions = [item for item in renderer.events if item["kind"] == "speech_revision" and item["at"] >= start]
                measured = audit(output_events, [*cycle_audio, *revisions])
                counts.update({key: value for key, value in measured.items()})
                counts["expected_stops"] += scene.kind == "speech_stop"
                interrupted = any(item["kind"] == "input_processed" and item.get("action") == "interrupt" for item in output_events)
                counts["correct_stops"] += interrupted and scene.kind == "speech_stop"
                counts["false_stops"] += interrupted and scene.kind != "speech_stop"
                record({"port": "verification", "kind": "cycle_complete", "cycle": cycles,
                        "speech_identity": scene.identity, "counts": measured, "restored": restored,
                        "knowledge_version": memory.ledger.version})
                output_events.clear()
                audio_events.clear()
                records.flush()
                cycles += 1
                state = {"phase": "running", "cycles": cycles, "elapsed_seconds": perf_counter() - origin,
                         "minimum_seconds": args.minimum_seconds, "counts": dict(counts),
                         "knowledge_version": memory.ledger.version, "delivered_samples": engine.delivered_samples,
                         "disk_free_bytes": shutil.disk_usage(args.output).free,
                         "utc": datetime.now(timezone.utc).isoformat(), "state_resets": 0}
                write_json(args.output / "status.json", state)
                if cycles % 10 == 0 or cycles == 1:
                    print(state, flush=True)
        finally:
            try:
                await session.close()
            finally:
                try:
                    await renderer.close()
                finally:
                    memory.close()
    state["phase"] = "finished"
    state["elapsed_seconds"] = perf_counter() - origin
    state["event_sha256"] = file_sha256(args.output / "events.jsonl.gz")
    write_json(args.output / "report.json", state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--acoustic", type=Path, required=True)
    parser.add_argument("--speech", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minimum-seconds", type=float, default=3600.)
    parser.add_argument("--espeak", default="espeak-ng")
    parser.add_argument("--record-wav", action="store_true")
    args = parser.parse_args()
    if args.minimum_seconds <= 0 or file_sha256(args.speech) != DATASET_SHA256:
        parser.error("a positive duration and the pinned speech corpus are required")
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "run.json", {"checkpoint_sha256": file_sha256(args.checkpoint),
               "acoustic_sha256": file_sha256(args.acoustic), "minimum_seconds": args.minimum_seconds,
               "started_utc": datetime.now(timezone.utc).isoformat(), "reset_between_cycles": False,
               "provenance": capture(("evaluation/narrative_session_endurance.py", "runtime/narrative_memory.py",
                                       "runtime/narrative_duplex.py", "runtime/coded_duplex.py", "runtime/duplex.py"))})
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
