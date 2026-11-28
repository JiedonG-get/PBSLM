"""Matched moving versus stationary native video streams."""

import numpy as np
import torch

from evaluation.duplex_scenarios import Scene, Step
from runtime.duplex import Pulse
from runtime.duplex_tokens import LISTEN, SPEAK


MOTION_KINDS = ("motion_left", "motion_right", "motion_still")
SPLITS = {"train": 619313, "validation": 734123, "test": 845723}


def frame(rng, x, y, color, *, test):
    yy, xx = np.ogrid[:24, :24]
    distance_x, distance_y = np.abs(xx - x), np.abs(yy - y)
    mask = (distance_x + distance_y <= 3) if test else (distance_x <= 3) & (distance_y <= 3)
    noise = rng.integers(9, 85 if test else 55, (24, 24, 3))
    noise[mask] = color
    return Pulse(frame=torch.from_numpy(noise.astype(np.uint8).transpose(2, 0, 1).copy()))


def motion_scene(split, index):
    rng = np.random.default_rng(SPLITS[split] + index // 3 * 331)
    index_kind = index % 3
    language = ("en", "zh")[(index // 3) % 2]
    # Both directions use the same two positions, in opposite presentation order.
    # Static examples use either of those two positions without displacement.
    left = int(rng.integers(5, 14))
    right = left + int(rng.integers(3, 6))
    y = int(rng.integers(6, 18))
    color = tuple(rng.integers(120, 241, 3))
    positions = ((right, left), (left, right), (left, left) if index % 2 else (right, right))[index_kind]
    frames = tuple(frame(rng, x, y, color, test=split == "test") for x in positions)
    if language == "en":
        request = ("Watch the moving object. After the next two frames, say which way it moved or if it stayed still."
                   if split == "train" else "Compare two upcoming frames and tell me the object's direction of motion, if any.")
        replies = ("The object moved left.", "The object moved right.", "The object stayed still.")
        fact = ("left", "right", "stayed still")[index_kind]
    else:
        request = ("看接下来的两帧，说一下物体向左、向右，还是没有移动。"
                   if split == "train" else "比对后面两帧画面，告诉我物体的移动方向，或者它是否静止。")
        replies = ("物体向左移动了。", "物体向右移动了。", "物体保持静止。")
        fact = ("向左", "向右", "静止")[index_kind]
    return Scene(f"motion-{split}-{index:05d}", MOTION_KINDS[index_kind], language, (
        Step(Pulse(text=request), LISTEN), Step(frames[0], LISTEN),
        Step(frames[1], SPEAK, replies[index_kind], True, fact),
    ))
