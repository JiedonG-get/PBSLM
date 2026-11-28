"""Send held-out speech and image events through the native transaction runtime."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import wave

import torch
from torch.nn import functional as F

from evaluation.duplex_speech import DATASET_SHA256
from evaluation.eval_parallel_runtime import port_inputs, state_size
from evaluation.parallel_speech import (
    AcousticEvents, CLASSES, OUTPUT_WORDS, STOP_EVENT, VOICE_START, canonical_outputs,
    episodes, load_codec, voice_examples,
)
from evaluation.parallel_stream_fixtures import vocabulary
from evaluation.provenance import capture
from models.duplex_acoustic import DuplexAcousticEncoder
from models.duplex_lm import file_sha256, load_checkpoint
from runtime.duplex_tokens import DuplexTokenizer
from runtime.parallel_stream import STOP, StreamRuntime
from training.train_duplex_acoustic import CLASSES as ACOUSTIC_LABELS
from training.train_duplex_text import write_json


SOURCES = (
    "evaluation/eval_parallel_speech_runtime.py", "evaluation/eval_parallel_runtime.py",
    "evaluation/parallel_speech.py", "models/parallel_audio_codec.py",
    "models/parallel_stream.py", "runtime/parallel_stream.py",
)


@torch.inference_mode()
def replay(model, batch, codec, recognizer, sides, commands, active):
    counts = Counter()
    latencies = []
    outputs = []
    blank = torch.zeros(1, codec.width)
    for index in range(batch.text.size(1)):
        runtime = StreamRuntime(model)
        audio = []
        for tick in range(batch.text.size(0)):
            start = perf_counter()
            runtime.receive(port_inputs(batch, tick, index))
            proposal = runtime.propose()
            if not runtime.commit(proposal):
                raise RuntimeError("the current output proposal was rejected")
            latencies.append(perf_counter() - start)
            target = int(batch.action[tick, index])
            counts["correct_actions"] += proposal.action == target
            counts["action_ticks"] += 1
            counts["stop_hits"] += proposal.action == STOP and target == STOP
            counts["requested_stops"] += target == STOP
            counts["false_stops"] += proposal.action == STOP and target != STOP
            if VOICE_START <= tick <= STOP_EVENT:
                audio.append(proposal.output.audio if proposal.output.audio is not None else blank)
                if proposal.output.audio is not None:
                    counts["audio_while_listening"] += 1
                    counts["thinking_while_emitting_and_listening"] += proposal.thought
        emitted = torch.tensor([part is not blank for part in audio])
        waveform = codec.decode(torch.cat(audio))
        waveform = waveform * emitted[:, None]
        outputs.append(waveform.flatten())
    waveforms = torch.stack(outputs)
    expected = sides.new_tensor([ACOUSTIC_LABELS.index(word) for word in OUTPUT_WORDS])[sides]
    heard = recognizer(F.pad(waveforms, (0, recognizer.samples - waveforms.size(1))))[1].argmax(-1)
    full = active & (commands != CLASSES.index("stop"))
    counts["heard_word_correct"] = int(((heard == expected) & full).sum())
    counts["uninterrupted_outputs"] = int(full.sum())
    return {
        "counts": dict(counts),
        "one_stream_state_bytes": state_size(runtime.state),
        "median_seconds_per_tick": median(latencies),
    }, waveforms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speech", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--codec", type=Path, required=True)
    parser.add_argument("--scorer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model, checkpoint = load_checkpoint(args.checkpoint, args.tokenizer)
    if checkpoint["stage"] != "parallel-speech":
        parser.error("expected a speech interaction checkpoint")
    settings = checkpoint["settings"]
    for path, expected in (
        (args.speech, DATASET_SHA256),
        (args.codec, settings["codec_sha256"]),
        (args.scorer, settings["scorer_sha256"]),
    ):
        if file_sha256(path) != expected:
            parser.error(f"checksum mismatch for {path.name}")
    tok = DuplexTokenizer.load(args.tokenizer)
    codes = vocabulary(tok)
    symbols = (codes["signal"], codes["quiet"], tok.encode("L")[0], tok.encode("R")[0])
    codec = AcousticEvents(load_codec(args.codec, "cpu"))
    training, _ = voice_examples(args.speech, codec, "train", 140)
    test, _ = voice_examples(args.speech, codec, "test", 42)
    payload = torch.load(args.scorer, weights_only=True, map_location="cpu")
    if tuple(payload["classes"]) != ACOUSTIC_LABELS:
        parser.error("scorer's label vocabulary changed")
    recognizer = DuplexAcousticEncoder(classes=len(ACOUSTIC_LABELS))
    recognizer.load_state_dict(payload["weights"])
    recognizer.eval()
    batch, side, command, active = episodes(test, canonical_outputs(training),
                                            torch.Generator().manual_seed(51535),
                                            160, model.config.image_side, symbols, held_out=True)
    report, output = replay(model.eval(), batch, codec, recognizer, side, command, active)
    args.output.mkdir(parents=True)
    data = output[:12].clamp(-1, 1).mul(32767).round().to(torch.int16).numpy().astype("<i2")
    with wave.open(str(args.output / "continuous-output.wav"), "wb") as recording:
        recording.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        recording.writeframes(data.tobytes())
    report.update({
        "format": "pbslm.parallel_speech.runtime.v1",
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "output_audio_sha256": file_sha256(args.output / "continuous-output.wav"),
        "episodes": 160, "recorded_examples": 12,
        "settings": {key: settings[key] for key in ("codec_sha256", "scorer_sha256", "corpus_sha256")},
        "provenance": capture(SOURCES),
    })
    write_json(args.output / "report.json", report)
    print(json.dumps(report["counts"], ensure_ascii=False))


if __name__ == "__main__":
    main()
