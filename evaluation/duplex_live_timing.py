"""Measure native speech playback while frames and human voice keep arriving."""

import argparse
import asyncio
import math
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory

import torch

from evaluation.duplex_spoken_view import spoken_view_scenes
from evaluation.duplex_speech import DATASET_SHA256
from evaluation.duplex_triple import triple_scenes
from evaluation.provenance import capture
from models.duplex_lm import AUDIO_SAMPLES, SAMPLE_RATE, file_sha256, load_checkpoint
from runtime.duplex import ACTION_NAMES, DuplexEngine, DuplexSession, Pulse
from runtime.duplex_media import media_pulses
from runtime.duplex_tokens import INTERRUPT, RESUME, DuplexTokenizer
from runtime.duplex_voice import SpeechRenderer
from training.train_duplex_text import write_json


SOURCES = (
    "evaluation/duplex_live_timing.py", "evaluation/duplex_triple.py", "evaluation/duplex_spoken_view.py", "evaluation/duplex_speech.py",
    "runtime/duplex.py", "runtime/duplex_voice.py", "runtime/duplex_media.py", "models/duplex_lm.py",
)


def mix_playback(scene, playback, relative_db):
    positions = [index for index, step in enumerate(scene.steps)
                 if isinstance(step.event, Pulse) and step.event.voice is not None]
    if not positions:
        return scene
    original = torch.cat([scene.steps[index].event.voice for index in positions])
    offset = int.from_bytes(sha256(scene.identity.encode()).digest()[:4], "little") % len(playback)
    indices = (torch.arange(len(original)) + offset) % len(playback)
    echo = playback[indices]
    echo_rms = echo.square().mean().sqrt()
    if echo_rms == 0:
        raise ValueError("selected playback segment is silent")
    gain = (10 ** (relative_db / 20)) * original.square().mean().sqrt() / echo_rms
    # Scale the mixture together when necessary to preserve the gain ratio.
    mixture = original + gain * echo
    mixture = mixture / mixture.abs().max().clamp_min(1)
    steps = list(scene.steps)
    for index, waveform in zip(positions, mixture.split(AUDIO_SAMPLES), strict=True):
        step = steps[index]
        steps[index] = replace(step, event=replace(step.event, voice=waveform))
    return replace(scene, steps=tuple(steps))


async def wait_for_audio(renderer, timeout):
    start = perf_counter()
    while perf_counter() - start < timeout:
        if next((event for event in renderer.events if event["kind"] == "audio_started"), None):
            return
        await asyncio.sleep(.01)


async def measured_scene(engine, scene, wav, executable, *, fixed_ingress=False, output_interval=.1, pace_audio=False):
    renderer = SpeechRenderer(scene.language, wav=wav, executable=executable)
    session = DuplexSession(engine, language=scene.language, on_event=renderer.observe, output_interval=output_interval,
                            output_ready=renderer.can_accept if pace_audio else None)
    if pace_audio:
        renderer.on_capacity_change = session.wake_output
    actual = []
    frame_seconds = AUDIO_SAMPLES / SAMPLE_RATE
    try:
        pending = []
        for index, step in enumerate(scene.steps):
            scheduled = None
            if fixed_ingress and index >= 1:
                if index == 1:
                    origin = perf_counter()
                scheduled = origin + (index - 1) * frame_seconds
            elif not fixed_ingress and 2 <= index < 7:
                if index == 2:
                    await wait_for_audio(renderer, 2.0)
                    origin = perf_counter()
                scheduled = origin + (index - 2) * frame_seconds
            if scheduled is not None:
                await asyncio.sleep(max(0, scheduled - perf_counter()))
            if isinstance(step.event, Pulse):
                ticket = session.submit(step.event)
            elif step.event == RESUME:
                ticket = session.resume()
            else:
                ticket = session.interrupt()
            row = {"expected_action": ACTION_NAMES[step.action], "scheduled_at": scheduled,
                   "expected_fact": step.fact, "target": step.words if step.complete else None}
            if fixed_ingress and index >= 1:
                pending.append((ticket, row))
            else:
                actual.append({"input": await ticket, **row})
        for ticket, row in pending:
            actual.append({"input": await ticket, **row})
        await session.flush()
        timeline = list(session.journal)
    finally:
        await session.close()
        await renderer.close()
    speech = list(renderer.events)
    utterances = {}
    for event in timeline:
        if event["kind"] == "output_committed":
            epoch = event["speech_epoch"]
            utterances[epoch] = utterances.get(epoch, "") + event["text"]
    finished = [row for row in actual if row["target"]]
    full_responses = sum(
        row["target"].strip().casefold() == utterances.get(row["input"]["speech_epoch"], "").strip().casefold()
        for row in finished if row["expected_action"] in ("speak", "resume", "revise")
    )
    expected_full_responses = sum(row["expected_action"] in ("speak", "resume", "revise") for row in finished)
    spans = [item for item in speech if item["kind"] == "audio_finished" and item["emitted_bytes"]]
    mixed = [row for row in actual if {"frame", "voice"} <= set(row["input"]["channels"])]
    blocks = [(start, end) for span in spans for start, end in span["blocks"]]
    overlap = sum(any(start <= row["input"]["received_at"] < end for start, end in blocks) for row in mixed)
    deadlines = [(row["scheduled_at"], row["input"]) for row in actual if row["scheduled_at"] is not None]
    admission_offsets = [max(0.0, item["received_at"] - due) for due, item in deadlines]
    decision_seconds = [item["at"] - item["received_at"] for _, item in deadlines]
    stop = [row for row in actual if row["expected_action"] == ACTION_NAMES[INTERRUPT]]
    cut = [row["input"] for row in stop if row["input"]["action"] == "interrupt"]
    stale_writes = sum(
        item["kind"] == "audio_started" and item["at"] >= received["at"]
        and item["epoch"] < received["speech_epoch"]
        for received in cut for item in speech
    )
    stale_blocks = sum(
        start >= received["received_at"] and span["epoch"] < received["speech_epoch"]
        for received in cut for span in spans for start, _ in span["blocks"]
    )
    updates = [row for row in actual if row["expected_action"] == "revise"]
    return {
        "id": scene.identity, "kind": scene.kind, "input": actual, "model_events": timeline,
        "wav_origin": renderer.wav_origin,
        "max_arrival_offset_seconds": max(admission_offsets, default=0.0),
        "max_decision_seconds": max(decision_seconds, default=0.0),
        "playback": speech, "output": "".join(row["text"] for row in timeline if row["kind"] == "output_committed"),
        "full_output_match": full_responses, "expected_full_output": expected_full_responses,
        "visual_and_voice_arrivals": len(mixed), "arrivals_during_pcm": overlap,
        "matched_stop_during_decode": sum(row["during_speech"] for row in cut),
        "expected_stops": len(stop), "matched_stops": len(cut),
        "expected_revisions": len(updates), "matched_revisions": sum(row["input"]["action"] == "revise" for row in updates),
        "stale_pcm_starts_after_stop": stale_writes, "stale_pcm_blocks_after_ingress": stale_blocks,
        "speech_buffer_overflows": renderer.overflows,
        "pcm_bytes": sum(row["emitted_bytes"] for row in spans),
    }


async def run(engine, scenes, output_dir, executable, *, fixed_ingress=False, output_interval=.1, pace_audio=False):
    results = []
    for index, scene in enumerate(scenes):
        result = await measured_scene(engine, scene, output_dir / f"voice-{index:03d}.wav", executable,
                                      fixed_ingress=fixed_ingress, output_interval=output_interval, pace_audio=pace_audio)
        results.append(result)
        print(scene.identity, result["arrivals_during_pcm"], result["matched_stops"], result["pcm_bytes"], flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--speech", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--espeak", default="espeak-ng")
    parser.add_argument("--wav-directory", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--clips-per-command", type=int, default=4)
    parser.add_argument("--supported-brief", action="store_true")
    parser.add_argument("--fixed-ingress", action="store_true")
    parser.add_argument("--output-interval", type=float, default=.1)
    parser.add_argument("--pace-audio", action="store_true")
    parser.add_argument("--microphone-playback", type=Path)
    parser.add_argument("--microphone-playback-db", type=float)
    parser.add_argument("--spoken-view", action="store_true")
    parser.add_argument("--paired-spoken-view", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if not math.isfinite(args.output_interval) or args.output_interval < 0:
        parser.error("output interval must be finite and nonnegative")
    if (args.microphone_playback is None) != (args.microphone_playback_db is None):
        parser.error("provide a playback recording and its microphone gain together")
    if args.microphone_playback_db is not None and not -80 <= args.microphone_playback_db <= 20:
        parser.error("microphone playback gain must be between -80 and 20 dB")
    if args.output.exists() or args.clips_per_command < 1:
        parser.error("provide a new output and a positive number of clips")
    if file_sha256(args.speech) != DATASET_SHA256:
        parser.error("speech source checksum mismatch")
    model, _ = load_checkpoint(args.checkpoint, args.tokenizer)
    engine = DuplexEngine(model.to(args.device), DuplexTokenizer.load(args.tokenizer),
                          precision="float16" if args.device == "cuda" else "float32")
    if args.spoken_view:
        scenarios = spoken_view_scenes(args.speech, args.split, args.clips_per_command, paired=args.paired_spoken_view)
    else:
        scenarios = triple_scenes(args.speech, args.split, args.clips_per_command, supported_brief=args.supported_brief)
    if args.microphone_playback is not None:
        with closing(media_pulses(args.microphone_playback)) as packets:
            audio = [pulse.audio for _, pulse in packets if pulse.audio is not None]
        if not audio:
            parser.error("microphone playback recording has no audio")
        playback = torch.cat(audio)
        scenarios = [mix_playback(scene, playback, args.microphone_playback_db) for scene in scenarios]
    if args.wav_directory is None:
        with TemporaryDirectory() as root:
            rows = asyncio.run(run(engine, scenarios, Path(root), args.espeak, fixed_ingress=args.fixed_ingress,
                                   output_interval=args.output_interval, pace_audio=args.pace_audio))
    else:
        args.wav_directory.mkdir(parents=True)
        rows = asyncio.run(run(engine, scenarios, args.wav_directory, args.espeak, fixed_ingress=args.fixed_ingress,
                                   output_interval=args.output_interval, pace_audio=args.pace_audio))
    columns = ("full_output_match", "expected_full_output", "visual_and_voice_arrivals", "arrivals_during_pcm", "matched_stops",
               "matched_stop_during_decode", "expected_stops", "expected_revisions", "matched_revisions",
               "stale_pcm_starts_after_stop", "stale_pcm_blocks_after_ingress", "speech_buffer_overflows", "pcm_bytes")
    write_json(args.output, {
        "format": "pbslm.duplex_live_timing.v1", "split": args.split, "scenes": len(rows),
        "checkpoint_sha256": file_sha256(args.checkpoint), "speech_source_sha256": DATASET_SHA256,
        "paired_spoken_view": args.paired_spoken_view, "supported_brief": args.supported_brief, "fixed_ingress": args.fixed_ingress, "spoken_view": args.spoken_view,
        "output_interval_seconds": args.output_interval, "pace_audio": args.pace_audio,
        "microphone_playback_db": args.microphone_playback_db,
        "microphone_playback_sha256": file_sha256(args.microphone_playback) if args.microphone_playback else None,
        "timing": "Actual eSpeak PCM paced at the audio sample clock and written to WAV. Human voice and images enter in real time.",
        "counts": {name: sum(item[name] for item in rows) for name in columns}, "trials": rows,
        "provenance": capture(SOURCES),
    })


if __name__ == "__main__":
    main()
