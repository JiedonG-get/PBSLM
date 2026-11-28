"""Replay knowledge updates and held-out raw speech on independent real-time clocks."""

import argparse
import asyncio
from collections import Counter
from dataclasses import asdict
import gzip
import json
from pathlib import Path
from time import perf_counter

import torch

from evaluation.duplex_speech import DATASET_SHA256, speech_scenes
from evaluation.eval_coded_memory import pool, stable_world
from evaluation.provenance import capture
from models.address_reader import load_reader
from models.duplex_lm import file_sha256
from models.program_memory import ProgramMemory
from models.streaming_stop import load_stop
from runtime.coded_duplex import CodedDuplexEngine
from runtime.coded_memory import CodedMemory, open_session, slot_for
from runtime.duplex import DuplexSession, Pulse, Revocation
from runtime.duplex_voice import SpeechRenderer
from runtime.online_learning import Feedback
from training.train_duplex_text import write_json


SOURCES = ("evaluation/coded_duplex_replay.py", "runtime/coded_duplex.py", "runtime/coded_memory.py",
           "runtime/duplex.py", "runtime/duplex_voice.py", "models/program_memory.py",
           "models/address_reader.py", "models/streaming_stop.py")


def audit(events, playback):
    blocks = [(start, end, item["epoch"]) for item in playback if item["kind"] == "audio_finished"
              for start, end in item["blocks"]]
    revisions = sorted((item["at"], item["epoch"]) for item in playback if item["kind"] == "speech_revision")
    arrivals = {item["sequence"]: item["at"] for item in events if item["kind"] == "input_received"}
    decisions = {item["sequence"]: item["at"] for item in events
                 if item["kind"] in ("input_processed", "input_failed", "feedback_committed")}
    counts = Counter()
    counts["played_blocks"] = len(blocks)
    for at in arrivals.values():
        counts["input_while_playing"] += any(start <= at < end for start, end, _ in blocks)
    for start, end, epoch in blocks:
        current = [value for at, value in revisions if at <= start]
        counts["stale_block_starts"] += bool(current) and epoch != current[-1]
        counts["block_starts_before_input_decision"] += any(
            admitted <= start < decisions.get(sequence, float("inf")) for sequence, admitted in arrivals.items()
        )
    return dict(counts)


async def replay(args, reader, memory, acoustic, threshold, query, scene, index):
    folder = args.output / f"trial-{index:03d}"
    folder.mkdir()
    adapter = CodedMemory(reader, memory, file_sha256(args.checkpoint), threshold=args.reader_threshold)
    ledger = open_session(adapter, folder / "updates.sqlite3")
    engine = CodedDuplexEngine(ledger, acoustic=acoustic, stop_threshold=threshold)
    renderer = SpeechRenderer("en", wav=folder / "playback.wav", executable=args.espeak,
                              on_audio=engine.acknowledge_audio)

    def observe(event):
        engine.observe_event(event)
        renderer.observe(event)

    session = DuplexSession(engine, ledger=ledger, think_every=2, output_interval=.16,
                            on_event=observe, output_ready=renderer.can_accept)
    renderer.on_capacity_change = session.wake_output
    origin = perf_counter()
    sources = []
    failures = []
    original = memory.answer(*query.address)
    changed = (original + 1) % 16
    feedback = Feedback(f"trial-{index}-update", slot_for(*query.address), query.text, str(changed), "synthetic-replay")

    async def at(seconds, kind, operation):
        await asyncio.sleep(max(0., origin + seconds - perf_counter()))
        sources.append({"kind": kind, "at": perf_counter(), "scheduled": seconds})
        try:
            return await operation()
        except (ValueError, RuntimeError) as error:
            failures.append({"kind": kind, "error": f"{type(error).__name__}: {error}"})
            return None

    async def voice():
        waveforms = [step.event.audio for step in scene.steps[1:]]
        waveforms += [torch.zeros_like(waveforms[0])] * 3
        for tick, waveform in enumerate(waveforms):
            # Admit each 256 ms window only after all its samples have arrived.
            await at(1. + (tick + 1) * .256, "voice", lambda waveform=waveform: session.submit(Pulse(voice=waveform)))

    async def updates():
        await at(.65, "correction", lambda: session.feedback(feedback))
        await at(.85, "duplicate", lambda: session.feedback(feedback))
        await at(3.4, "revoke", lambda: session.feedback(Revocation(f"trial-{index}-revoke", feedback.event_id,
                                                                   "synthetic-replay")))
        await at(4.2, "resume", session.resume)

    try:
        await at(0., "question", lambda: session.submit(Pulse(text=query.text)))
        await asyncio.gather(voice(), updates())
        await session.flush()
    finally:
        try:
            await session.close()
        finally:
            await renderer.close()
    value, _ = adapter.resolve(query.text)
    journal = list(session.journal)
    playback = list(renderer.events)
    counts = audit(journal, playback)
    voices = [item for item in journal if item["kind"] == "input_processed" and item["channels"] == ["voice"]]
    stopped = any(item["action"] == "interrupt" for item in voices)
    counts.update({"expected_stop": scene.kind == "speech_stop", "observed_stop": stopped,
                   "false_stop": scene.kind != "speech_stop" and stopped,
                   "correct_stop": scene.kind == "speech_stop" and stopped,
                   "final_value_restored": value == original, "feedback_failures": len(failures),
                   "delivered_samples": engine.delivered_samples,
                   "verified_work_steps": sum(item["kind"] == "checked_reasoning" for item in engine.trace)})
    output = {"query": asdict(query), "speech_identity": scene.identity, "speech_kind": scene.kind,
              "initial_value": original, "corrected_value": changed, "origin": origin, "sources": sources,
              "events": journal, "playback": playback, "engine_trace": list(engine.trace),
              "failures": failures, "counts": counts, "feedback_audit": ledger.audit(),
              "pcm_clock": "software real-time, 22.05 kHz mono, 20 ms output blocks"}
    ledger.close()
    raw = json.dumps(output, ensure_ascii=False, allow_nan=False).encode()
    (folder / "timeline.json.gz").write_bytes(gzip.compress(raw, mtime=0))
    counts["timeline_sha256"] = file_sha256(folder / "timeline.json.gz")
    counts["recording_sha256"] = file_sha256(folder / "playback.wav")
    return counts


async def run(args):
    reader, _ = load_reader(args.checkpoint)
    acoustic, checkpoint = load_stop(args.acoustic)
    threshold = checkpoint["validation"]["threshold"]
    with ProgramMemory(args.knowledge) as memory:
        _, regions, _ = stable_world(args.world_seed, memory.sites)
        candidates = pool(107771, memory.sites, regions, split="validation", count=args.scenes * 8)
        selected = [query for query in candidates if query.address is not None and memory.answer(*query.address) is not None]
        if len(selected) < args.scenes:
            raise RuntimeError("not enough oracle-known query opportunities")
        utterances = speech_scenes(args.speech, "test", args.scenes)
        positives = [scene for scene in utterances if scene.kind == "speech_stop"]
        negatives = [scene for scene in utterances if scene.kind != "speech_stop"]
        scenes = [positives[index // 2] if index % 2 == 0 else negatives[index // 2] for index in range(args.scenes)]
        rows = []
        for index, (query, scene) in enumerate(zip(selected, scenes)):
            row = await replay(args, reader, memory, acoustic, threshold, query, scene, index)
            rows.append(row)
            write_json(args.output / "progress.json", {"phase": "running", "trials": rows})
            print({"trial": index, **row}, flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--knowledge", type=Path, required=True)
    parser.add_argument("--acoustic", type=Path, required=True)
    parser.add_argument("--speech", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--espeak", default="espeak-ng")
    parser.add_argument("--scenes", type=int, default=12)
    parser.add_argument("--reader-threshold", type=float, default=0.)
    parser.add_argument("--world-seed", type=int, default=56189)
    args = parser.parse_args()
    if args.scenes < 2 or file_sha256(args.speech) != DATASET_SHA256 or not 0 <= args.reader_threshold <= 2:
        parser.error("use the pinned speech corpus, at least two scenes and a valid threshold")
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    provenance = capture(SOURCES)
    rows = asyncio.run(run(args))
    totals = Counter()
    for row in rows:
        totals.update({key: int(value) for key, value in row.items() if isinstance(value, (int, bool))})
    report = {"phase": "finished", "scenes": args.scenes, "reader_threshold": args.reader_threshold,
              "checkpoint_sha256": file_sha256(args.checkpoint), "knowledge_sha256": file_sha256(args.knowledge),
              "acoustic_sha256": file_sha256(args.acoustic), "speech_sha256": DATASET_SHA256,
              "counts": dict(totals), "trials": rows, "provenance": provenance}
    write_json(args.output / "report.json", report)


if __name__ == "__main__":
    main()
