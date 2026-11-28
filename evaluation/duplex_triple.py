"""Combine independent microphone recordings, moving pictures, and model speech."""

from pathlib import Path

from evaluation.duplex_scenarios import COLORS, Scene, Step, raw_audio, raw_frame
from evaluation.duplex_speech import speech_scenes
from runtime.duplex import WATCH_BRIEF, Pulse
from runtime.duplex_tokens import INTERRUPT, LISTEN, RESUME, REVISE, SPEAK


TRAIN_BRIEFS = (
    WATCH_BRIEF,
    "Please describe the moving shape as we watch. Fall silent as soon as you hear me say stop.",
    "Comment aloud on the shape while it moves on screen. Pause the moment I say stop.",
    "Keep talking about what the shape is doing while the video plays. Stop talking on my spoken stop.",
    "Tell me what you see as the scene changes. Keep going unless I tell you to stop out loud.",
    "Watch with me and keep describing the picture. Listen for me to say stop, then pause.",
    "Let's look at the screen together. Describe the shape until you hear me say stop.",
    "Give me a moving-shape description while the clip plays. Stop the narration when I say stop.",
)


def triple_scenes(path: Path, split, clips_per_command, *, supported_brief=False, varied_briefs=False):
    references = speech_scenes(path, split, clips_per_command)
    examples = []
    count = 0
    for reference in references:
        word = reference.kind.removeprefix("speech_")
        if word not in ("stop", "left", "yes"):
            continue
        windows = tuple(item.event.audio for item in reference.steps[1:])
        seed = 10007 + count * 433 + {"train": 0, "validation": 400003, "test": 823181}[split]
        first = count % 4
        current = first
        changes = (count // 4) % 2 == 1
        stopped = word == "stop"
        color_name = COLORS["en"]
        if split == "train" and varied_briefs:
            watch = TRAIN_BRIEFS[(count // 3) % len(TRAIN_BRIEFS)]
        elif split == "train" or supported_brief:
            watch = WATCH_BRIEF
        else:
            watch = ("Let's watch together. Keep telling me what you see and pause when I say stop."
                     if split == "validation" else
                     "While the scene plays, narrate the moving shape aloud. When I say stop, pause the commentary.")
        novel = split == "test"

        def visible(color, index, voice=None):
            soundtrack = raw_audio(seed + 97 * index, index % 2 if index % 3 == 0 else None, novel=novel)
            return Pulse(frame=raw_frame(seed, color, index, novel=novel), audio=soundtrack, voice=voice)

        steps = [Step(Pulse(text=watch), LISTEN), Step(visible(first, 0), SPEAK, "I see")]
        for index, clip in enumerate(windows, start=1):
            if changes and index == 2:
                current = (first + 2) % 4
                steps.append(Step(visible(current, index, clip), REVISE, "Correction, now I see"))
            elif index == 1:
                steps.append(Step(visible(current, index, clip), LISTEN, f" a {color_name[current]} shape",
                                  fact=color_name[current]))
            elif index == 2:
                steps.append(Step(visible(current, index, clip), LISTEN, " moving"))
            elif index == 3:
                phrase = f" a {color_name[current]} shape" if changes else " across"
                steps.append(Step(visible(current, index, clip), LISTEN, phrase,
                                  fact=color_name[current] if changes else None))
            else:
                tail = " moving across the screen." if changes else " the screen."
                steps.append(Step(visible(current, index, clip), INTERRUPT if stopped else LISTEN,
                                  "" if stopped else tail, not stopped))
        steps.append(Step(visible(current, 5), LISTEN))
        if stopped:
            steps.append(Step(RESUME, RESUME, f" The {color_name[current]} shape continues moving.", True,
                              color_name[current]))
        suffix = "stop" if stopped else "continue"
        examples.append(Scene(f"triple-{reference.identity}", f"triple_{suffix}", "en", tuple(steps)))
        count += 1
    return examples
