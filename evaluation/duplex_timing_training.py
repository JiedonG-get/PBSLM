"""Vary output boundaries and near-field acoustics without changing event order."""

from dataclasses import replace
from hashlib import sha256
import random
import re

import numpy as np
import torch

from runtime.duplex import Pulse
from runtime.duplex_tokens import INTERRUPT, LISTEN, REVISE, SPEAK


def speech_boundaries(text):
    return [match.end() for match in re.finditer(r"\S+", text)]


def distributed_prefix(text, count, finished, rng):
    """Assign contiguous output prefixes to a phase's timeline."""
    word_ends = speech_boundaries(text)
    if not word_ends:
        return [""] * count, None
    if finished:
        last = len(word_ends)
    else:
        last = rng.randint(1, len(word_ends))
    possible = [rng.randint(0, last) for _ in range(count - 1)]
    # Often produce the beginning before the next sensory window. Keep some
    # rows where another input arrives before the first visible word.
    if possible and rng.random() < .8:
        possible[0] = max(1, possible[0])
    cuts = [*sorted(possible), last]
    indices = [0, *word_ends]
    chunks = [text[indices[a]:indices[b]] for a, b in zip([0, *cuts[:-1]], cuts, strict=True)]
    end = next((index for index, cut in enumerate(cuts) if cut == len(word_ends)), None) if finished else None
    return chunks, end


def jitter_scene(scene):
    """Use the same target observations at multiple partial-output positions."""
    seed = int.from_bytes(sha256(scene.identity.encode()).digest()[:8], "big")
    rng = random.Random(seed)
    steps = list(scene.steps)
    for index, step in enumerate(steps):
        if step.action not in (SPEAK, REVISE):
            continue
        phase = []
        for offset in range(index, len(steps)):
            current = scene.steps[offset]
            if offset != index and current.action != LISTEN:
                break
            phase.append(current)
            if current.complete:
                break
        if not phase:
            continue
        complete = phase[-1].complete
        text = "".join(step.words for step in phase)
        chunks, end = distributed_prefix(text, len(phase), complete, rng)
        # Fact annotations are used only for copying supervision and scoring.
        # Keep them when the corresponding value is wholly present in one chunk.
        facts = tuple(step.fact for step in phase if step.fact)
        for offset, (original, chunk) in enumerate(zip(phase, chunks, strict=True)):
            fact = next((value for value in facts if value in chunk), None)
            steps[index + offset] = replace(original, words=chunk, complete=offset == end, fact=fact)

    positions = [index for index, step in enumerate(steps)
                 if isinstance(step.event, Pulse) and step.event.voice is not None]
    if positions:
        windows = [steps[index].event.voice.numpy() for index in positions]
        raw = np.concatenate(windows)
        acoustic = np.random.default_rng(seed)
        shift = int(acoustic.integers(-600, 601))
        shifted = np.zeros_like(raw)
        if shift < 0:
            shifted[:shift] = raw[-shift:]
        elif shift > 0:
            shifted[shift:] = raw[:-shift]
        else:
            shifted[:] = raw
        shifted *= acoustic.uniform(.50, 1.35)
        shifted += acoustic.normal(0, acoustic.uniform(.001, .009), size=len(shifted)).astype(np.float32)
        for index, voice in zip(positions, np.split(shifted.clip(-1, 1), len(positions)), strict=True):
            step = steps[index]
            steps[index] = replace(step, event=replace(step.event, voice=torch.from_numpy(voice)))
    if scene.kind.startswith("triple_"):
        # In a live player the first picture may arrive before any soundtrack
        # window. A few later pieces can also be delayed by their source clock.
        for index, step in enumerate(steps):
            event = step.event
            if not isinstance(event, Pulse) or event.frame is None:
                continue
            if index == 1 and rng.random() < .6:
                steps[index] = replace(step, event=replace(event, audio=None))
            elif event.voice is None and rng.random() < .20:
                steps[index] = replace(step, event=replace(event, frame=None))
    return replace(scene, identity=scene.identity + "-jitter", steps=tuple(steps))
