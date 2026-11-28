"""Speaker-disjoint raw speech-command streams from the public TensorFlow subset."""

from collections import defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import PurePosixPath
import random
import wave
from zipfile import ZipFile

import numpy as np
import torch

from evaluation.duplex_scenarios import Scene, Step
from models.duplex_lm import AUDIO_SAMPLES, SAMPLE_RATE
from runtime.duplex import Pulse
from runtime.duplex_tokens import INTERRUPT, LISTEN, SPEAK


DATASET_SHA256 = "49650f2341b26d886b46b3f4fb8fed59e30300b17550f1ee4a768b3106cf93a0"
COMMANDS = {
    "right": "right", "go": "go", "no": "no", "left": "left",
    "stop": "stop", "up": "up", "down": "down", "yes": "yes",
}
REPLIES = {
    "right": "I'll move right.", "left": "I'll move left.",
    "up": "I'll go up.", "down": "I'll go down.",
    "stop": "Okay, stopping.", "go": "Okay, going.",
    "yes": "Understood. Yes.", "no": "Understood. No.",
}


def speaker_split(name):
    speaker = PurePosixPath(name).stem.split("_nohash_", 1)[0]
    bucket = int.from_bytes(sha256(speaker.encode()).digest()[:4], "big") % 100
    return "test" if bucket < 15 else "validation" if bucket < 25 else "train"


def waveform(blob):
    with wave.open(BytesIO(blob), "rb") as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            raise ValueError("expected mono 16-bit 16 kHz speech")
        samples = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")
    padded = np.zeros(4 * AUDIO_SAMPLES, dtype=np.float32)
    padded[:min(len(samples), len(padded))] = samples[:len(padded)].astype(np.float32) / 32768.0
    return padded


def speech_scenes(path, split, clips_per_command, *, interruption=False):
    if split not in ("train", "validation", "test") or clips_per_command < 1:
        raise ValueError("valid speech split and positive clip count required")
    with ZipFile(path) as data:
        candidates = defaultdict(list)
        for filename in sorted(data.namelist()):
            parts = PurePosixPath(filename).parts
            if len(parts) == 3 and parts[0] == "mini_speech_commands" and filename.endswith(".wav"):
                command = parts[1]
                if command in COMMANDS and speaker_split(filename) == split:
                    candidates[command].append(filename)
        chosen = {command: random.Random(917).sample(candidates[command], clips_per_command)
                  for command in COMMANDS}
        examples = []
        for index, filenames in enumerate(zip(*chosen.values(), strict=True)):
            for command, filename in zip(chosen, filenames, strict=True):
                en = ("I'll say a single word. Acknowledge it after I'm done speaking."
                      if split == "train" else "Listen to the word I say, then respond to the spoken command.")
                if index % 2:
                    en = ("Listen for one spoken command and then acknowledge it."
                          if split == "train" else "Please act on the short voice command that follows.")
                intro = Step(Pulse(text=en), LISTEN)
                audio = waveform(data.read(filename))
                windows = [Pulse(audio=torch.from_numpy(part)) for part in np.split(audio, 4)]
                pieces = tuple(Step(pulse, LISTEN) for pulse in windows[:-1])
                reply = Step(windows[-1], SPEAK, REPLIES[command], True, REPLIES[command])
                identifier = f"speech-{split}-{command}-{PurePosixPath(filename).stem}"
                examples.append(Scene(identifier, f"speech_{command}", "en", (intro, *pieces, reply)))
                if interruption and command in ("stop", "left", "yes"):
                    stage = (Step(Pulse(text="Start describing the orchard. If I say stop, stop talking immediately."), SPEAK,
                                  "The orchard"),)
                    if split != "train":
                        stage = (Step(Pulse(text="Tell me about the orchard. Stop the narration if I say stop."), SPEAK,
                                      "The orchard"),)
                    slices = (" has narrow paths", " between tall trees", " with low branches")
                    overlap = tuple(Step(pulse, LISTEN, part) for pulse, part in zip(windows, slices))
                    stopping = command == "stop"
                    final = (Step(windows[-1], INTERRUPT) if stopping else
                             Step(windows[-1], LISTEN, " and a quiet stream nearby.", True))
                    category = "speech_stop_during" if stopping else "speech_background_during"
                    examples.append(Scene(identifier + "-during", category, "en", (*stage, *overlap, final)))
    return examples
