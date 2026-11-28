"""Replay held-out inputs through the native incremental decoder and scheduler."""

import argparse
import asyncio
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from evaluation.duplex_correction_cases import correction_cases
from evaluation.duplex_human_video import human_video_scenes
from evaluation.duplex_motion import motion_scene
from evaluation.duplex_scenarios import scene, scene_digest
from evaluation.duplex_spoken_view import spoken_view_scenes
from evaluation.duplex_speech import DATASET_SHA256, speech_scenes
from evaluation.duplex_triple import triple_scenes
from evaluation.duplex_watch import watch_scene
from evaluation.provenance import capture
from models.duplex_lm import file_sha256, load_checkpoint
from runtime.duplex import ACTION_NAMES, THINK_EVERY, DuplexEngine, DuplexSession, Pulse
from runtime.duplex_tokens import INTERRUPT, DuplexTokenizer
from training.train_duplex_text import write_json


ARMS = ("native", "no_thought", "mask_frames", "mask_audio", "mask_voice", "serial")
MEDIA_KINDS = {"vision", "audio", "fusion", "media_correction", "media_silent"}
SOURCES = (
    "models/duplex_lm.py", "runtime/duplex.py", "runtime/duplex_tokens.py",
    "evaluation/duplex_human_video.py", "evaluation/duplex_correction_cases.py", "evaluation/duplex_scenarios.py", "evaluation/duplex_replay.py", "evaluation/duplex_speech.py", "evaluation/duplex_spoken_view.py", "evaluation/duplex_motion.py", "evaluation/duplex_watch.py", "evaluation/duplex_triple.py",
)


def normalized(text):
    return " ".join(text.casefold().split())


async def replay(engine, example, *, arm="native"):
    session = DuplexSession(engine, language=example.language,
                            think_every=0 if arm == "no_thought" else THINK_EVERY)
    arrivals = []
    trace = []

    def words(revision):
        return "".join(item["text"] for item in session.journal
                       if item["kind"] == "output_committed" and item["revision"] == revision)

    try:
        for index, step in enumerate(example.steps):
            event = step.event
            if isinstance(event, Pulse):
                if arm == "mask_frames" and event.frame is not None:
                    event = replace(event, frame=torch.zeros_like(event.frame))
                if arm == "mask_audio" and event.audio is not None:
                    event = replace(event, audio=torch.zeros_like(event.audio))
                if arm == "mask_voice" and event.voice is not None:
                    event = replace(event, voice=torch.zeros_like(event.voice))
                ticket = session.submit(event)
            else:
                ticket = session.interrupt() if event == INTERRUPT else session.resume()
            receipt = await asyncio.wait_for(ticket, 60)
            arrivals.append(receipt)
            if (step.words and not step.complete and arm != "serial"
                    and (receipt["action"] in ("speak", "revise", "resume")
                         or (receipt["action"] == "listen" and receipt["during_speech"]))):
                # The next input arrives once the scheduled amount of speech has
                # been exposed. Speech content itself never becomes an input.
                await session.wait_event(lambda item: item["revision"] == receipt["revision"] and (
                    item["kind"] == "speech_ended" or
                    (item["kind"] == "output_committed" and len(words(receipt["revision"])) >= len(step.words))
                ))
            else:
                await session.flush()
        trace = list(session.journal)
    finally:
        await session.close()
    rows = []
    stale = 0
    for index, (step, receipt) in enumerate(zip(example.steps, arrivals, strict=True)):
        revision = receipt["revision"]
        outputs = [item for item in trace if item["kind"] == "output_committed" and item["revision"] == revision]
        heard = "".join(item["text"] for item in outputs)
        next_at = arrivals[index + 1]["received_at"] if index + 1 < len(arrivals) else None
        if next_at is not None:
            stale += sum(item["at"] > next_at for item in outputs)
        observed = normalized(heard)
        expected = normalized(step.words)
        correct_words = observed == expected if step.complete or not expected else observed.startswith(expected)
        rows.append({
            "index": index, "expected_action": ACTION_NAMES[step.action], "action": receipt["action"],
            "expected": step.words, "delivered": heard, "expected_full_response": step.complete,
            "words_correct": correct_words, "during_speech": receipt["during_speech"],
            "expected_fact": step.fact,
            "fact_correct": all(normalized(part) in observed for part in step.fact.split("|")) if step.fact else None,
            "channels": receipt.get("channels", []),
            "decision_seconds": receipt["at"] - receipt["received_at"],
            "first_output_seconds": outputs[0]["at"] - receipt["received_at"] if outputs else None,
        })
    return {
        "scene": example.identity, "category": example.kind, "language": example.language,
        "steps": rows, "stale_commits": stale, "discarded_candidates": sum(
            item["kind"] == "candidate_discarded" for item in trace
        ), "thought_steps": sum(item["kind"] == "thought_step" for item in trace),
    }


def scores(records):
    counts = Counter()
    decision, first = [], []
    for item in records:
        counts["scenes"] += 1
        counts["stale_commits"] += item["stale_commits"]
        counts["discarded_candidates"] += item["discarded_candidates"]
        counts["thought_steps"] += item["thought_steps"]
        actions, content = True, True
        for step in item["steps"]:
            counts["actions"] += 1
            right_action = step["action"] == step["expected_action"]
            counts["correct_actions"] += right_action
            counts[f"expected_{step['expected_action']}"] += 1
            counts[f"correct_{step['expected_action']}"] += right_action
            actions &= right_action
            content &= step["words_correct"]
            decision.append(step["decision_seconds"])
            if step["first_output_seconds"] is not None:
                first.append(step["first_output_seconds"])
            if step["expected_full_response"]:
                counts["full_responses"] += 1
                counts["correct_full_responses"] += step["words_correct"]
            if step["expected_fact"] is not None:
                counts["fact_responses"] += 1
                counts["correct_fact_responses"] += step["fact_correct"]
            if {"frame", "voice"} <= set(step.get("channels", [])) and step["during_speech"]:
                counts["vision_and_voice_during_speech"] += 1
            if step["expected_action"] == "interrupt" and "voice" in step.get("channels", []):
                counts["spoken_interruptions_during_speech"] += step["during_speech"] and right_action
            if step["expected_action"] == "revise":
                counts["revise_during_speech"] += step["during_speech"]
        counts["scenes_all_actions_correct"] += actions
        counts["scenes_all_words_correct"] += content
        counts["scenes_all_correct"] += actions and content
    return {**counts, "median_decision_seconds": median(decision),
            "median_first_output_seconds": median(first) if first else None}


async def run(engine, examples, arms):
    outputs = {}
    for arm in arms:
        start = perf_counter()
        selected = [item for item in examples if item.kind in MEDIA_KINDS or item.kind.startswith(("speech_", "motion_", "watch_", "triple_", "kth_", "spoken_view_"))
                    or arm not in ("mask_frames", "mask_audio")]
        records = []
        for example in selected:
            records.append(await replay(engine, example, arm=arm))
        output = {
            "scores": scores(records), "by_category": {
                kind: scores(rows) for kind in sorted({row["category"] for row in records})
                if (rows := [item for item in records if item["category"] == kind])
            },
            "by_language": {language: scores(rows) for language in ("en", "zh")
                            if (rows := [item for item in records if item["language"] == language])},
            "measurements": records, "elapsed_seconds": perf_counter() - start,
        }
        outputs[arm] = output
        print(arm, output["scores"], flush=True)
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--scenes", type=int, default=104)
    parser.add_argument("--diversified", action="store_true")
    parser.add_argument("--human-video", type=Path)
    parser.add_argument("--human-video-per-action", type=int, default=16)
    parser.add_argument("--motion-scenes", type=int, default=0)
    parser.add_argument("--correction-holdout", action="store_true")
    parser.add_argument("--watch-scenes", type=int, default=0)
    parser.add_argument("--speech", type=Path)
    parser.add_argument("--spoken-interruptions", action="store_true")
    parser.add_argument("--triple-per-command", type=int, default=0)
    parser.add_argument("--spoken-view-per-command", type=int, default=0)
    parser.add_argument("--paired-spoken-view", action="store_true")
    parser.add_argument("--supported-brief", action="store_true")
    parser.add_argument("--speech-per-command", type=int, default=16)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=("native", "no_thought", "mask_frames", "mask_audio"))
    args = parser.parse_args()
    if args.speech_per_command < 0 or args.triple_per_command < 0:
        parser.error("speech and triple clip counts must be nonnegative")
    if (args.spoken_interruptions or args.triple_per_command or args.spoken_view_per_command) and args.speech is None:
        parser.error("spoken interruption replay requires the speech archive")
    if min(args.scenes, args.motion_scenes, args.watch_scenes) < 0 or args.output.exists() or (
        args.scenes + args.motion_scenes + args.watch_scenes == 0 and args.speech is None and not args.correction_holdout and args.human_video is None
    ):
        parser.error("provide a positive scene count and a new output path")
    engine_model, saved = load_checkpoint(args.checkpoint, args.tokenizer)
    if saved["stage"] != "interaction":
        parser.error("an interaction checkpoint is required")
    checkpoint_info = {"progress": saved["progress"], "settings": saved["settings"],
                       "config": saved["config"], "sha256": file_sha256(args.checkpoint)}
    del saved
    precision = "float16" if args.device == "cuda" else "float32"
    engine = DuplexEngine(engine_model.to(args.device), DuplexTokenizer.load(args.tokenizer), precision=precision)
    examples = [scene(args.split, index, diversified=args.diversified) for index in range(args.scenes)]
    examples.extend(motion_scene(args.split, index) for index in range(args.motion_scenes))
    examples.extend(watch_scene(args.split, index) for index in range(args.watch_scenes))
    if args.speech is not None:
        if file_sha256(args.speech) != DATASET_SHA256:
            parser.error("speech command archive checksum mismatch")
        if args.speech_per_command:
            examples.extend(speech_scenes(args.speech, args.split, args.speech_per_command,
                                         interruption=args.spoken_interruptions))
        if args.triple_per_command:
            examples.extend(triple_scenes(args.speech, args.split, args.triple_per_command,
                                          supported_brief=args.supported_brief))
        if args.spoken_view_per_command:
            examples.extend(spoken_view_scenes(args.speech, args.split, args.spoken_view_per_command, paired=args.paired_spoken_view))
    if args.correction_holdout:
        examples.extend(correction_cases())
    if args.human_video is not None:
        examples.extend(human_video_scenes(args.human_video, args.split, limit=args.human_video_per_action))
    if not examples:
        parser.error("at least one replay scene is required")
    results = asyncio.run(run(engine, examples, args.arms))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, {
        "format": "pbslm.duplex.replay.v1", "split": args.split, "scenes": len(examples),
        "human_video_sha256": file_sha256(args.human_video / "manifest.json") if args.human_video else None,
        "paired_spoken_view": args.paired_spoken_view, "spoken_view_per_command": args.spoken_view_per_command, "supported_brief": args.supported_brief, "triple_per_command": args.triple_per_command, "correction_holdout": args.correction_holdout, "spoken_interruptions": args.spoken_interruptions,
        "diversified": args.diversified, "motion_scenes": args.motion_scenes, "watch_scenes": args.watch_scenes, "speech_source_sha256": DATASET_SHA256 if args.speech else None,
        "scenes_sha256": scene_digest(examples), "checkpoint": checkpoint_info,
        "tokenizer_sha256": file_sha256(args.tokenizer), "device": args.device, "precision": precision,
        "arms": results, "provenance": capture(SOURCES),
    })


if __name__ == "__main__":
    main()
