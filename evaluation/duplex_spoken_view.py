"""Answer a spoken selection about objects in the same continuously visible image."""

from pathlib import Path

import numpy as np
import torch

from evaluation.duplex_scenarios import COLORS, PIXELS, Scene, Step, raw_audio
from evaluation.duplex_speech import speech_scenes
from runtime.duplex import Pulse
from runtime.duplex_tokens import LISTEN, REVISE, SPEAK


BRIEFS = (
    "Watch the two shapes and describe what you see. If I say left or right, tell me that shape's color.",
    "Keep describing the picture. Listen for left or right, then say the requested object's color.",
    "Watch both shapes. When you hear left or right, reply with the color on that side.",
)
HELD_BRIEF = "Let's keep watching. If my voice says left or right, tell me the color of the shape there."


def two_colors(seed, colors, phase, *, novel):
    rng = np.random.default_rng(seed)
    yy, xx = np.ogrid[:24, :24]
    raw = rng.integers(10, 78 if novel else 48, size=(24, 24, 3))
    for column, color in enumerate(colors):
        center = (6, 18)[column]
        vertical = int(rng.integers(5, 17)) + (phase % 3)
        ax, ay = abs(xx - center), abs(yy - vertical)
        mask = ax + ay <= 4 if novel else ax ** 2 + ay ** 2 <= 16
        raw[mask] = PIXELS[color] + rng.integers(-18, 19, size=(mask.sum(), 3))
    return torch.from_numpy(raw.clip(0, 255).astype(np.uint8).transpose(2, 0, 1).copy())


def spoken_view_scenes(path: Path, split, per_command, *, paired=False):
    clips = speech_scenes(path, split, per_command)
    result = []
    width = len(clips) // per_command
    for index, clip in enumerate(clips):
        word = clip.kind.removeprefix("speech_")
        if word not in ("left", "right", "yes", "no"):
            continue
        example = index // width if paired else index
        seed = 80213 + example * 13 + {"train": 0, "validation": 94001, "test": 171797}[split]
        rng = np.random.default_rng(seed)
        colors = tuple(int(i) for i in rng.choice(4, size=2, replace=False))
        waves = [part.event.audio for part in clip.steps[1:]]
        requested = word in ("left", "right")
        side = int(word == "right")
        opening = BRIEFS[example % len(BRIEFS)] if split == "train" else HELD_BRIEF
        tag = f"spoken_view_{word}" if requested else "spoken_view_background"
        layouts = (colors, colors[::-1]) if paired else (colors,)
        for layout, palette in enumerate(layouts):
            target = COLORS["en"][palette[side]]
            revised = f"The {word} shape is {target}."

            def pulse(phase, voice=None):
                return Pulse(frame=two_colors(seed, palette, phase, novel=split == "test"),
                             audio=raw_audio(seed + phase, None, novel=split == "test"), voice=voice)

            fact = f"{word}|{target}" if paired else target
            steps = (Step(Pulse(text=opening), LISTEN), Step(pulse(0), SPEAK, "I see"),
                     Step(pulse(1, waves[0]), LISTEN, " two"),
                     Step(pulse(2, waves[1]), LISTEN, " colored"),
                     Step(pulse(3, waves[2]), LISTEN, " shapes"),
                     (Step(pulse(4, waves[3]), REVISE, revised, True, fact) if requested else
                      Step(pulse(4, waves[3]), LISTEN, " in the picture.", True)),
                     Step(pulse(5), LISTEN))
            identity = f"view-{clip.identity}" if not paired else f"view-pair-{example:03d}-{layout}-{word}"
            result.append(Scene(identity, tag, "en", steps))
    return result
