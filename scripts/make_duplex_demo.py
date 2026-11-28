"""Render a small audiovisual playback fixture and its separate voice track."""

import argparse
from fractions import Fraction
from pathlib import Path
import wave

import numpy as np

from evaluation.duplex_speech import DATASET_SHA256
from evaluation.duplex_triple import triple_scenes
from models.duplex_lm import AUDIO_SAMPLES, SAMPLE_RATE, file_sha256


def create(args):
    import av

    if file_sha256(args.speech) != DATASET_SHA256:
        raise ValueError("speech source checksum mismatch")
    items = [case for case in triple_scenes(args.speech, "test", 8) if case.kind == "triple_stop"]
    selected = items[args.case]
    args.output.mkdir(parents=True)
    clip = args.output / "shape-film.mp4"
    voice = args.output / "near-field-stop.wav"
    captured = [step.event for step in selected.steps[1:7]]
    expected_voice = [pulse.voice for pulse in captured if pulse.voice is not None]

    with wave.open(str(voice), "wb") as pcm:
        pcm.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        windows = np.concatenate([source.numpy() for source in expected_voice])
        pcm.writeframes((windows.clip(-1, 1) * 32767).astype("<i2").tobytes())

    with av.open(str(clip), "w") as film:
        picture = film.add_stream("mpeg4", rate=4)
        picture.width = picture.height = 192
        picture.pix_fmt = "yuv420p"
        soundtrack = film.add_stream("aac", rate=SAMPLE_RATE)
        soundtrack.layout = "mono"
        for index, pulse in enumerate(captured):
            pixels = pulse.frame.permute(1, 2, 0).numpy()
            pixels = pixels.repeat(8, axis=0).repeat(8, axis=1)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts = index
            for packet in picture.encode(frame):
                film.mux(packet)
            sound = av.AudioFrame.from_ndarray(pulse.audio.numpy()[None, :], format="fltp", layout="mono")
            sound.sample_rate = SAMPLE_RATE
            sound.time_base = Fraction(1, SAMPLE_RATE)
            sound.pts = index * AUDIO_SAMPLES
            for packet in soundtrack.encode(sound):
                film.mux(packet)
        for stream in (picture, soundtrack):
            for packet in stream.encode():
                film.mux(packet)
    return clip, voice, selected.identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speech", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", type=int, choices=range(8), default=0)
    print(*create(parser.parse_args()))


if __name__ == "__main__":
    main()
