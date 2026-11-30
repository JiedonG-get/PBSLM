"""Continue real-clock relational audio interaction with bounded retained artifacts."""

import argparse
import asyncio
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import shutil
from time import perf_counter

import torch

from evaluation.duplex_speech import DATASET_SHA256, speech_scenes
from evaluation.narrative_duplex_replay import trial
from evaluation.provenance import capture
from models.duplex_lm import file_sha256
from models.narrative_reader import load_narrative_reader
from models.streaming_stop import load_stop
from training.train_duplex_text import write_json


async def run(args):
    reader, _ = load_narrative_reader(args.checkpoint)
    acoustic, checkpoint = load_stop(args.acoustic)
    scenes = speech_scenes(args.speech, "test", 63)
    samples = [scene for scene in scenes if scene.kind == "speech_stop"]
    background = [scene for scene in scenes if scene.kind != "speech_stop"]
    totals = {}
    cycle = 0
    seconds = 0.
    maximum_file_bytes = 0
    if args.resume:
        previous = json.loads((args.output / "status.json").read_bytes())
        cycle, seconds, totals = previous["cycles"], previous["effective_seconds"], previous["counts"]
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / "run.json", {"minimum_seconds": args.minimum_seconds,
                   "started_utc": datetime.now(timezone.utc).isoformat(),
                   "checkpoint_sha256": file_sha256(args.checkpoint), "acoustic_sha256": file_sha256(args.acoustic),
                   "source_sha256": DATASET_SHA256, "keep_every": args.keep_every,
                   "provenance": capture(("evaluation/coded_joint_endurance.py", "evaluation/narrative_duplex_replay.py",
                                           "runtime/narrative_duplex.py", "runtime/coded_duplex.py", "runtime/duplex.py"))})
    while seconds < args.minimum_seconds:
        began = perf_counter()
        scene = samples[(cycle // 2) % len(samples)] if cycle % 2 == 0 else background[(cycle // 2) % len(background)]
        scratch = args.output / f"trial-{cycle:03d}"
        if scratch.exists():
            archive = args.output / f"uncompleted-{cycle:03d}"
            if archive.exists():
                raise RuntimeError("an unresolved interrupted trial already exists")
            scratch.rename(archive)
        row = await trial(args, reader, acoustic, checkpoint["validation"]["threshold"], scene, cycle)
        seconds += perf_counter() - began
        for key, value in row.items():
            if isinstance(value, (int, bool)):
                totals[key] = totals.get(key, 0) + int(value)
        trial_path = args.output / f"trial-{cycle:03d}"
        with gzip.open(args.output / "timelines.jsonl.gz", "ab") as records:
            raw = gzip.decompress((trial_path / "timeline.json.gz").read_bytes())
            records.write(raw + b"\n")
        row.update(cycle=cycle, effective_seconds=seconds, utc=datetime.now(timezone.utc).isoformat())
        with (args.output / "metrics.jsonl").open("a", encoding="utf-8", buffering=1) as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        if cycle % args.keep_every:
            shutil.rmtree(trial_path)
        cycle += 1
        maximum_file_bytes = max(maximum_file_bytes, sum(file.stat().st_size for file in args.output.rglob("*") if file.is_file()))
        disk = shutil.disk_usage(args.output)
        state = {"phase": "finished" if seconds >= args.minimum_seconds else "running", "cycles": cycle,
                 "effective_seconds": seconds, "minimum_seconds": args.minimum_seconds, "counts": totals,
                 "maximum_output_file_bytes": maximum_file_bytes, "disk_free_bytes": disk.free,
                 "utc": datetime.now(timezone.utc).isoformat()}
        write_json(args.output / "status.json", state)
        if cycle == 1 or cycle % 10 == 0:
            print(state, flush=True)
        if disk.free < 2 * (1 << 30):
            raise RuntimeError("insufficient storage for the next auditable interaction cycle")
    write_json(args.output / "report.json", state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--acoustic", type=Path, required=True)
    parser.add_argument("--speech", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--espeak", default="espeak-ng")
    parser.add_argument("--minimum-seconds", type=float, default=36000.)
    parser.add_argument("--keep-every", type=int, default=500)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.minimum_seconds <= 0 or args.keep_every < 1 or file_sha256(args.speech) != DATASET_SHA256:
        parser.error("a positive duration, retention interval and the pinned speech data are required")
    torch.set_num_threads(2)
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
