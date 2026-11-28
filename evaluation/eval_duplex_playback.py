"""Replay held-out inputs on an independent clock with acknowledged playback."""

import argparse
import asyncio
from collections import Counter
from pathlib import Path
from time import perf_counter
import wave

import torch

from evaluation.duplex_speech import DATASET_SHA256
from evaluation.eval_parallel_runtime import port_inputs
from evaluation.parallel_speech import (CLASSES, VOICE_START, AcousticEvents, canonical_outputs, episodes,
                                        load_codec, voice_examples)
from evaluation.parallel_stream_fixtures import vocabulary
from evaluation.provenance import capture
from models.duplex_lm import AUDIO_SAMPLES, file_sha256, load_checkpoint
from models.parallel_audio_codec import SAMPLE_RATE
from models.streaming_stop import load_stop
from runtime.duplex_playback import DuplexPlayback
from runtime.duplex_tokens import DuplexTokenizer
from runtime.parallel_stream import STOP, StreamRuntime
from training.train_duplex_text import write_json


SOURCES = (
    "evaluation/eval_duplex_playback.py", "evaluation/parallel_speech.py",
    "runtime/duplex_playback.py", "runtime/parallel_stream.py", "models/parallel_stream.py",
)


async def replay(model, codec, batch, index, stop=None, raw=None):
    device = next(model.parameters()).device
    runtime = StreamRuntime(model)
    duplex = DuplexPlayback(runtime, codec)
    source = [port_inputs(batch, tick, index) for tick in range(batch.text.size(0))]
    events = []
    pcm = []
    source_ended = asyncio.Event()
    block_seconds = codec.codec.config.samples / SAMPLE_RATE
    event_seconds = codec.samples / SAMPLE_RATE
    offers = asyncio.Queue()
    origin = perf_counter()

    def log(kind, **data):
        events.append({"kind": kind, "seconds": perf_counter() - origin, **data})

    async def observe():
        heard_stop = False
        for tick, ports in enumerate(source):
            await asyncio.sleep(max(0., origin + tick * event_seconds - perf_counter()))
            log("received", tick=tick, scheduled=tick * event_seconds)
            probe = None
            if stop is not None and not heard_stop and tick >= VOICE_START:
                samples = (tick - VOICE_START + 1) * codec.samples
                probe = lambda: stop(raw, samples)
            confirmed = await asyncio.to_thread(duplex.receive, ports, stop_probe=probe)
            if confirmed:
                log("microphone_stop", tick=tick)
                heard_stop = True
            offers.put_nowait(tick)
        offers.put_nowait(None)
        source_ended.set()

    async def predict():
        while (tick := await offers.get()) is not None:
            deadline = origin + (tick + 1) * event_seconds
            retries = 0
            while True:
                proposal = await asyncio.to_thread(duplex.propose)
                accepted = await asyncio.to_thread(duplex.offer, proposal, delivered=("text", "vision"))
                if accepted or not offers.empty() or perf_counter() >= deadline:
                    break
                retries += 1
                await asyncio.sleep(block_seconds / 4)
            log("proposed", tick=tick, action=proposal.action, target=int(batch.action[tick, index]),
                accepted=accepted, audio=proposal.output.audio is not None,
                text=proposal.output.text is not None, vision=proposal.output.vision is not None, retries=retries)

    async def playback():
        deadline = origin
        while not source_ended.is_set() or perf_counter() < origin + len(source) * event_seconds:
            await asyncio.sleep(max(0., deadline - perf_counter()))
            block = duplex.next_block()
            if block is None:
                pcm.append(torch.zeros(codec.codec.config.samples))
            else:
                log("playing", sequence=block.sequence)
                pcm.append(block.pcm.float().cpu())
            elapsed = perf_counter()
            deadline = elapsed + block_seconds
            await asyncio.sleep(max(0., deadline - perf_counter()))
            if block is not None:
                acknowledged = await asyncio.to_thread(duplex.acknowledge, block.sequence)
                if not acknowledged:
                    raise RuntimeError("an in-flight block lost its playback acknowledgment")
                log("completed", sequence=block.sequence)

    async def think():
        while not source_ended.is_set():
            committed = await asyncio.to_thread(duplex.compute)
            if committed:
                log("thought")
            await asyncio.sleep(block_seconds * 2)

    await asyncio.gather(observe(), predict(), playback(), think())
    n = 0
    playing = None
    counts = Counter()
    for event in events:
        kind = event["kind"]
        if kind == "playing":
            playing = event["sequence"]
            counts["played_audio_blocks"] += 1
        elif kind == "completed":
            if event["sequence"] != playing:
                raise RuntimeError("playback events are out of sequence")
            playing = None
        elif kind == "received":
            n += 1
            counts["input_while_playing"] += playing is not None
        elif kind == "thought":
            counts["thought_while_playing"] += playing is not None
        elif kind == "proposed":
            counts["accepted_decisions"] += event["accepted"]
            counts["correct_decisions"] += event["accepted"] and event["action"] == event["target"]
            counts["stop_opportunities"] += event["target"] == STOP
            counts["correct_stops"] += event["accepted"] and event["target"] == event["action"] == STOP
    counts["input_events"] = n
    counts["reasoning_updates"] = runtime.thoughts
    target_stop = any(int(action) == STOP for action in batch.action[:, index])
    accepted_stop = any(event["kind"] == "proposed" and event["accepted"] and event["action"] == STOP
                        for event in events)
    counts["stop_scenes"] = int(target_stop)
    counts["scenes_with_correct_stop"] = int(target_stop and accepted_stop)
    counts["scenes_with_false_stop"] = int(not target_stop and accepted_stop)
    return dict(counts), events, torch.cat(pcm).to(device)


async def run(model, codec, batch, repeats, stop=None, waveforms=None):
    results, waves, trails = Counter(), [], []
    for index in range(repeats):
        counts, events, pcm = await replay(model, codec, batch, index, stop,
                                           waveforms[index] if waveforms is not None else None)
        results.update(counts)
        waves.append(pcm.cpu())
        trails.append(events)
    return dict(results), torch.cat(waves), trails


def make_stop_gate(model, threshold):
    @torch.inference_mode()
    def stop(waveform, samples):
        # One observation contains only audio available at that clock boundary.
        first = max(0, samples - 4 * AUDIO_SAMPLES)
        window = waveform[first:samples]
        left = max(0, 4 * AUDIO_SAMPLES - samples)
        right = 4 * AUDIO_SAMPLES - window.numel() - left
        padded = torch.nn.functional.pad(window, (left, right))
        logits = model(padded[None])[1]
        return bool(logits.sigmoid()[0, 0] >= threshold)

    return stop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--codec", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--speech", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenes", type=int, default=24)
    parser.add_argument("--seed", type=int, default=59431)
    parser.add_argument("--joint", action="store_true")
    parser.add_argument("--stop-detector", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.scenes < 1 or file_sha256(args.speech) != DATASET_SHA256:
        parser.error("use verified speech data and a positive scene count")
    if args.joint:
        from training.train_intrinsic_facts import open_export

        model = open_export(args.checkpoint, args.tokenizer, codec=args.codec).backbone
    else:
        model, checkpoint = load_checkpoint(args.checkpoint, args.tokenizer)
        if (checkpoint["stage"] != "parallel-speech"
                or file_sha256(args.codec) != checkpoint["settings"]["codec_sha256"]):
            parser.error("use a trained speech model and its matching codec")
    codec = AcousticEvents(load_codec(args.codec, "cpu"))
    train, _ = voice_examples(args.speech, codec, "train", 140)
    test, identities, raw = voice_examples(args.speech, codec, "test", 42, include_waveforms=True)
    tokenizer = DuplexTokenizer.load(args.tokenizer)
    words = vocabulary(tokenizer)
    symbols = (words["signal"], words["quiet"], tokenizer.encode("L")[0], tokenizer.encode("R")[0])
    choices = torch.empty(args.scenes, dtype=torch.long)
    batch, _, commands, _ = episodes(test, canonical_outputs(train), torch.Generator().manual_seed(args.seed),
                                      args.scenes, model.config.image_side, symbols, held_out=True,
                                      clip_indices=choices)
    gate = None
    threshold = None
    if args.stop_detector is not None:
        detector, record = load_stop(args.stop_detector)
        threshold = record["validation"]["threshold"]
        gate = make_stop_gate(detector, threshold)
    selected = [raw[CLASSES[int(command)]][choice] for command, choice in zip(commands, choices, strict=True)]
    args.output.mkdir(parents=True)
    counts, pcm, trails = asyncio.run(run(model.eval(), codec, batch, args.scenes, gate, selected))
    detector_scenes = Counter()
    for command, trail in zip(commands, trails, strict=True):
        triggered = next((event for event in trail if event["kind"] == "microphone_stop"), None)
        detector_scenes["stop_clips"] += int(CLASSES[int(command)] == "stop")
        detector_scenes["other_clips"] += int(CLASSES[int(command)] != "stop")
        if triggered is None:
            continue
        detector_scenes["trigger_on_stop_clip" if CLASSES[int(command)] == "stop" else "trigger_on_other_clip"] += 1
        accepted = next((event for event in trail if event["kind"] == "proposed" and event["accepted"]
                         and event["action"] == STOP and event["seconds"] >= triggered["seconds"]), None)
        if accepted is not None:
            detector_scenes["committed"] += 1
            detector_scenes["blocks_after_stop_commit"] += sum(event["kind"] == "playing"
                                                              and event["seconds"] > accepted["seconds"] for event in trail)
    recording = args.output / "playback.wav"
    with wave.open(str(recording), "wb") as handle:
        handle.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        handle.writeframes(pcm.clamp(-1, 1).mul(32767).round().to(torch.int16).numpy().astype("<i2").tobytes())
    report = {"format": "pbslm.duplex.playback_clock.v1", "scenes": args.scenes, "seed": args.seed, "counts": counts,
              "sink": "software PCM clock; no hardware buffer timing",
              "checkpoint_sha256": file_sha256(args.checkpoint), "codec_sha256": file_sha256(args.codec),
              "stop_detector_sha256": file_sha256(args.stop_detector) if args.stop_detector is not None else None,
              "stop_detector_threshold": threshold,
              "microphone": dict(detector_scenes),
              "speech_identities": [identities[CLASSES[int(command)]][choice]
                                    for command, choice in zip(commands, choices, strict=True)],
              "recording_sha256": file_sha256(recording), "provenance": capture((*SOURCES, "models/streaming_stop.py"))}
    write_json(args.output / "timeline.json", trails)
    write_json(args.output / "report.json", report)
    print(counts)


if __name__ == "__main__":
    main()
