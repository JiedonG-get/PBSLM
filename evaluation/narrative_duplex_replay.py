"""Independent-clock relational observations, revocation and raw voice during PCM."""

import argparse
import asyncio
from collections import Counter
import gzip
import json
from pathlib import Path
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


async def trial(args, reader, acoustic, threshold, scene, index):
    folder = args.output / f"trial-{index:03d}"
    folder.mkdir()
    memory = NarrativeSession(reader, file_sha256(args.checkpoint), folder / "observations.sqlite3")
    person, item = "zaster", "zamber"
    for event, text in (("initial", f"{person} went to the kitchen."), ("take", f"{person} got the {item}.")):
        memory.observe(event, text, "synthetic-replay")
    engine = NarrativeDuplexEngine(memory.ledger, acoustic=acoustic, stop_threshold=threshold)
    renderer = SpeechRenderer("en", wav=folder / "playback.wav", executable=args.espeak, on_audio=engine.acknowledge_audio)

    def observe(event):
        engine.observe_event(event)
        renderer.observe(event)

    session = DuplexSession(engine, ledger=memory.ledger, output_interval=.16, think_every=2,
                            on_event=observe, output_ready=renderer.can_accept)
    renderer.on_capacity_change = session.wake_output
    origin = perf_counter()
    changes = observation("move", f"{person} travelled to the office.", "synthetic-replay")
    failures = []

    async def at(seconds, kind, operation):
        await asyncio.sleep(max(0., origin + seconds - perf_counter()))
        try:
            await operation()
        except (ValueError, RuntimeError) as error:
            failures.append({"kind": kind, "error": f"{type(error).__name__}: {error}"})

    async def updates():
        await at(.65, "move", lambda: session.feedback(changes))
        await at(.85, "duplicate", lambda: session.feedback(changes))
        await at(3.4, "revoke", lambda: session.feedback(Revocation("undo", "move", "synthetic-replay")))
        await at(4.2, "resume", session.resume)

    async def voice():
        samples = [step.event.audio for step in scene.steps[1:]]
        samples.extend([torch.zeros_like(samples[0])] * 3)
        for tick, waveform in enumerate(samples):
            await at(1. + (tick + 1) * .256, "voice", lambda waveform=waveform: session.submit(Pulse(voice=waveform)))

    try:
        await session.submit(Pulse(text=f"Where is the {item}?"))
        await asyncio.gather(updates(), voice())
        await session.flush()
    finally:
        try:
            await session.close()
        finally:
            await renderer.close()
    value, evidence = memory.answer(f"Where is the {item}?")
    timeline = {"origin": origin, "events": list(session.journal), "playback": list(renderer.events),
                "engine_trace": list(engine.trace), "speech_identity": scene.identity,
                "speech_kind": scene.kind, "failures": failures, "final_answer": value,
                "final_evidence": evidence, "audit": memory.ledger.audit()}
    counts = audit(timeline["events"], timeline["playback"])
    heard = [item["phrase"] for item in engine.trace if item["kind"] == "heard_phrase"]
    stop = any(item["kind"] == "input_processed" and item["action"] == "interrupt" for item in session.journal)
    counts.update({"correct_stop": stop and scene.kind == "speech_stop", "expected_stop": scene.kind == "speech_stop",
                   "false_stop": stop and scene.kind != "speech_stop", "final_value_restored": value == "kitchen",
                   "audible_final_location": any("kitchen" in phrase.lower() for phrase in heard),
                   "audible_updated_location": any("office" in phrase.lower() for phrase in heard),
                   "feedback_failures": len(failures), "delivered_samples": engine.delivered_samples})
    completed_words = [item for item in engine.trace if item["kind"] == "heard_phrase" and "office" in item["phrase"].lower()]
    updates = [item for item in session.journal if item["kind"] == "feedback_committed" and item["receipt"]["slot"] == "observation:move"]
    counts["correction_to_audible_seconds"] = (
        next(item["at"] for item in renderer.events if item["kind"] == "audio_finished"
             and not item["interrupted"] and "office" in item["phrase"].lower()) - updates[0]["at"]
        if completed_words and updates else None
    )
    memory.close()
    raw = json.dumps(timeline, ensure_ascii=False, allow_nan=False).encode()
    (folder / "timeline.json.gz").write_bytes(gzip.compress(raw, mtime=0))
    counts.update(timeline_sha256=file_sha256(folder / "timeline.json.gz"), recording_sha256=file_sha256(folder / "playback.wav"))
    return counts


async def run(args):
    reader, _ = load_narrative_reader(args.checkpoint)
    acoustic, selected = load_stop(args.acoustic)
    utterances = speech_scenes(args.speech, "test", args.scenes)
    positive = [scene for scene in utterances if scene.kind == "speech_stop"]
    negative = [scene for scene in utterances if scene.kind != "speech_stop"]
    counts = []
    for index in range(args.scenes):
        scene = positive[index // 2] if index % 2 == 0 else negative[index // 2]
        result = await trial(args, reader, acoustic, selected["validation"]["threshold"], scene, index)
        counts.append(result)
        write_json(args.output / "progress.json", {"phase": "running", "trials": counts})
        print({"trial": index, **result}, flush=True)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--acoustic", type=Path, required=True)
    parser.add_argument("--speech", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--espeak", default="espeak-ng")
    parser.add_argument("--scenes", type=int, default=12)
    args = parser.parse_args()
    if args.scenes < 2 or file_sha256(args.speech) != DATASET_SHA256:
        parser.error("use at least two scenes and the pinned speech data")
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    provenance = capture(("evaluation/narrative_duplex_replay.py", "runtime/narrative_duplex.py",
                          "runtime/narrative_memory.py", "runtime/coded_duplex.py", "runtime/duplex.py",
                          "runtime/duplex_voice.py"))
    trials = asyncio.run(run(args))
    totals = Counter()
    for row in trials:
        totals.update({key: int(value) for key, value in row.items() if isinstance(value, (int, bool))})
    write_json(args.output / "report.json", {"phase": "finished", "counts": dict(totals), "scenes": args.scenes,
                                               "trials": trials, "checkpoint_sha256": file_sha256(args.checkpoint),
                                               "acoustic_sha256": file_sha256(args.acoustic), "provenance": provenance})


if __name__ == "__main__":
    main()
