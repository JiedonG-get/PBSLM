"""Person-disjoint streams from KTH's staged human action videos."""

import json
from pathlib import Path, PurePosixPath
import random
import re

import numpy as np
import torch

from evaluation.duplex_scenarios import Scene, Step
from models.duplex_lm import FRAME_SHAPE, file_sha256
from runtime.duplex import Pulse
from runtime.duplex_tokens import LISTEN, SPEAK


ACTIONS = {
    "walking": ("The person is walking.", "画面里的人在走路。", "walking", "走路"),
    "running": ("The person is running.", "画面里的人在跑步。", "running", "跑步"),
    "handwaving": ("The person is waving their arms.", "画面里的人在挥手。", "waving", "挥手"),
    "handclapping": ("The person is clapping their hands.", "画面里的人在拍手。", "clapping", "拍手"),
}
PEOPLE = {
    "train": (11, 12, 13, 14, 15, 16, 17, 18),
    "validation": (19, 20, 21, 23, 24, 25, 1, 4),
    "test": (22, 2, 3, 5, 6, 7, 8, 9, 10),
}
FRAMES = 8
SEQUENCES = re.compile(r"^(person(\d+)_(\w+)_d\d)\s+frames\s+(.+)$")


def parse_intervals(raw):
    for line in raw.splitlines():
        if match := SEQUENCES.match(line):
            video, person, action, intervals = match.groups()
            if action in ACTIONS:
                ranges = tuple((int(a), int(b)) for a, b in re.findall(r"(\d+)-(\d+)", intervals))
                if ranges:
                    yield video, int(person), action, ranges


def human_video_scenes(directory: Path, split, limit=None):
    if split not in PEOPLE or (limit is not None and limit < 1):
        raise ValueError("invalid human-video partition parameters")
    manifest = json.loads((directory / "manifest.json").read_bytes())
    if manifest["format"] != "pbslm.kth_video_frames.v1":
        raise ValueError("unsupported KTH frame manifest")
    frames_path = directory / "frames.npz"
    if file_sha256(frames_path) != manifest["frames_sha256"]:
        raise ValueError("KTH frame inventory checksum mismatch")
    entries = [row for row in manifest["rows"] if row["person"] in PEOPLE[split]]
    by_action = {action: [row for row in entries if row["action"] == action] for action in ACTIONS}
    samples = []
    for action, rows in by_action.items():
        if limit is not None:
            rows = random.Random(71).sample(rows, min(limit, len(rows)))
        samples.extend(rows)
    outcomes = []
    train_prompts = {
        "en": (
            "Watch the next few frames, then tell me how the person is moving.",
            "After you see a few frames, describe what the person is doing.",
        ),
        "zh": (
            "看接下来的画面，过几帧后告诉我人在做什么。",
            "接着看一会儿，之后说一下视频里的人在做什么。",
        ),
    }
    checked_prompts = {
        "en": ("Keep watching the screen for a moment and say what activity you observed.",),
        "zh": ("留意接下来的一小段画面，说说这个人在做什么。",),
    }
    with np.load(frames_path, allow_pickle=False) as frames:
        for index, entry in enumerate(samples):
            name = entry["clip"]
            if PurePosixPath(name).name != name:
                raise ValueError("invalid KTH frame inventory")
            language = ("en", "zh")[index % 2]
            column = 0 if language == "en" else 1
            options = (train_prompts if split == "train" else checked_prompts)[language]
            prompt = options[(index // 2) % len(options)]
            image = frames[name]
            if image.shape != (FRAMES, *FRAME_SHAPE) or image.dtype != np.uint8:
                raise ValueError(f"invalid frame stream for {name}")
            steps = [Step(Pulse(text=prompt), LISTEN)]
            for offset, pixels in enumerate(image):
                event = Pulse(frame=torch.from_numpy(pixels))
                if offset == len(image) - 1:
                    label = ACTIONS[entry["action"]]
                    steps.append(Step(event, SPEAK, label[column], True, label[column + 2]))
                else:
                    steps.append(Step(event, LISTEN))
            outcomes.append(Scene(f"kth-{split}-{name}", f"kth_{entry['action']}", language, tuple(steps)))
    return outcomes
