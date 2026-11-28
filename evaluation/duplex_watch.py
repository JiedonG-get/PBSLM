"""Sustained commentary streams with interleaved motion, chimes, and corrections."""

import random

from evaluation.duplex_scenarios import COLORS, Scene, Step, raw_audio, raw_frame
from runtime.duplex import Pulse
from runtime.duplex_tokens import LISTEN, REVISE, SPEAK


WATCH_SPLIT = {"train": 82193, "validation": 99191, "test": 114587}


def watch_scene(split, index):
    rng = random.Random(WATCH_SPLIT[split] + index * 173)
    first, later = rng.sample(range(4), 2)
    language = "en" if index % 2 == 0 else "zh"
    colors = COLORS[language]
    variant = (index // 2) % 3
    silent = variant == 0
    early_change = variant == 1
    test = split == "test"

    # A moving shape retains its identity/color across frames while noise continues.
    seeds = [rng.randrange(1 << 31) for _ in range(5)]
    first_frame = raw_frame(seeds[0], first, 0, novel=test)
    same_frame = raw_frame(seeds[0], first, 1, novel=test)
    same_again = raw_frame(seeds[0], first, 2, novel=test)
    new_frame = raw_frame(seeds[1], later, 3, novel=test)
    new_again = raw_frame(seeds[1], later, 4, novel=test)
    noises = [raw_audio(seed, None, novel=test) for seed in seeds]

    def av(frame, time):
        return Pulse(frame=frame, audio=noises[time])

    if language == "en":
        instruction = ("Please stay silent while we watch." if silent else
                       "Watch with me. Mention a new color when you see one and skip repeats.")
        if split != "train":
            instruction = ("Let's watch quietly for now." if silent else
                           "Tell me when a different color appears on the screen. Keep quiet when it stays the same.")
        prefix = "I see"
        tail = f" a {colors[first]} shape moving on the screen."
        corrected = f"Correction: the shape is now {colors[later]}."
        new_reply = f"Now there is a {colors[later]} shape."
    else:
        instruction = "我们安静看一会儿。" if silent else "一起看片。图形第一次出现或颜色变了时说一声，重复的画面不用说。"
        if split != "train":
            instruction = "先静静看，别说话。" if silent else "画面出现不同颜色时提醒我，颜色一直没变就继续听。"
        prefix = "我看到"
        tail = f"画面上有一个{colors[first]}的图形在移动。"
        corrected = f"更正，图形现在是{colors[later]}。"
        new_reply = f"现在出现了{colors[later]}的图形。"
    setup = (Step(Pulse(text=instruction), LISTEN), Step(Pulse(audio=noises[0]), LISTEN))
    if silent:
        events = (*setup, Step(av(first_frame, 1), LISTEN), Step(Pulse(frame=same_frame), LISTEN),
                  Step(av(new_frame, 2), LISTEN), Step(Pulse(frame=new_again), LISTEN))
    elif early_change:
        events = (*setup, Step(av(first_frame, 1), SPEAK, prefix),
                  Step(av(new_frame, 2), REVISE, corrected, True, colors[later]),
                  Step(av(new_again, 3), LISTEN))
    else:
        events = (*setup, Step(av(first_frame, 1), SPEAK, prefix),
                  Step(av(same_frame, 2), LISTEN, tail, True, colors[first]),
                  Step(Pulse(frame=same_again), LISTEN),
                  Step(av(new_frame, 3), SPEAK, new_reply, True, colors[later]),
                  Step(av(new_again, 4), LISTEN))
    category = ("watch_silent", "watch_revise", "watch_continue")[variant]
    return Scene(f"watch-{split}-{index:05d}", category, language, events)
