"""Extract fixed, causal frame samples from official KTH action clips."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np

from evaluation.duplex_human_video import ACTIONS, FRAMES, parse_intervals
from models.duplex_lm import FRAME_SHAPE, file_sha256


def decode_selected(blob, requested):
    import av

    _, height, width = FRAME_SHAPE
    frames = {}
    with av.open(BytesIO(blob)) as source:
        largest = max(requested)
        for frame_number, frame in enumerate(source.decode(video=0), start=1):
            if frame_number > largest:
                break
            if frame_number in requested:
                px = frame.to_ndarray(format="rgb24", width=width, height=height)
                frames[frame_number] = px.transpose(2, 0, 1).copy()
    return frames


def prepare(source, output):
    manifest_path = source / "sources.json"
    sources = json.loads(manifest_path.read_bytes())
    for row in sources:
        if file_sha256(source / row["file"]) != row["sha256"]:
            raise ValueError(f"checksum mismatch for {row['file']}")
    intervals = list(parse_intervals((source / "00sequences.txt").read_text(encoding="latin1")))

    def process(action):
        arrays, rows = {}, []
        with ZipFile(source / f"{action}.zip") as archive:
            filenames = {PurePosixPath(name).name.removesuffix("_uncomp.avi"): name
                         for name in archive.namelist() if name.endswith("_uncomp.avi")}
            for stem, person, label, spans in intervals:
                if label != action or stem not in filenames:
                    continue
                # Sample a span chronologically. The first model output is scored only
                # after the last sampled frame has reached the runtime.
                positions = [tuple(np.linspace(first, last, FRAMES, dtype=int)) for first, last in spans]
                required = {index for span in positions for index in span}
                decoded = decode_selected(archive.read(filenames[stem]), required)
                for index, frames in enumerate(positions):
                    if not all(number in decoded for number in frames):
                        continue
                    key = f"{stem}_{index}"
                    arrays[key] = np.stack([decoded[number] for number in frames])
                    rows.append({"clip": key, "person": person, "action": action,
                                 "frame_numbers": [int(number) for number in frames]})
        print(action, len(rows), flush=True)
        return arrays, rows

    output.mkdir(parents=True)
    frames, selections = {}, []
    with ThreadPoolExecutor(max_workers=len(ACTIONS)) as pool:
        for arrays, rows in pool.map(process, ACTIONS):
            frames.update(arrays)
            selections.extend(rows)
    if not frames:
        raise ValueError("no KTH frames decoded")
    np.savez_compressed(output / "frames.npz", **frames)
    (output / "manifest.json").write_text(json.dumps({
        "format": "pbslm.kth_video_frames.v1", "sources": sources, "rows": selections,
        "frames_sha256": file_sha256(output / "frames.npz"),
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.source, args.output)


if __name__ == "__main__":
    main()
