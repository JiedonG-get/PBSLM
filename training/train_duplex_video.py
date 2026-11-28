"""Calibrate the native temporal video encoder on person-disjoint action streams."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from evaluation.duplex_human_video import ACTIONS, human_video_scenes
from evaluation.provenance import capture
from models.duplex_lm import file_sha256
from models.duplex_video import DuplexVideoEncoder
from training.train_duplex_text import write_json


FORMAT = "pbslm.duplex_video_temporal.v1"
CLASSES = tuple(ACTIONS)


def arrays(source, split, device):
    fixtures = human_video_scenes(source, split)
    frames = torch.stack([torch.stack([step.event.frame for step in row.steps[1:]]) for row in fixtures])
    labels = torch.tensor([CLASSES.index(row.kind.removeprefix("kth_")) for row in fixtures])
    return frames.to(device), labels.to(device)


def augment(inputs, rng, device):
    images = inputs.float() / 255
    masks = torch.rand((len(images), 1, 1, 1, 1), generator=rng).to(device) >= .5
    images = torch.where(masks, images, images.flip(-1))
    offsets = torch.randint(-2, 3, (2,), generator=rng)
    images = images.roll(tuple(offsets.tolist()), (-2, -1))
    levels = torch.rand((len(images), 2), generator=rng).to(device)
    gain = (.7 + .6 * levels[:, 0]).reshape(-1, 1, 1, 1, 1)
    brightness = (.1 * (levels[:, 1] - .5)).reshape(-1, 1, 1, 1, 1)
    return (images * gain + brightness).clamp(0, 1)


@torch.inference_mode()
def score(model, pairs, batch_size, *, static=False):
    frames, labels = pairs
    tokens = []
    for batch in frames.split(batch_size):
        if static:
            batch = batch[:, -1:].expand(-1, model.frame_count, -1, -1, -1)
        tokens.append(model(batch.float() / 255)[1].argmax(-1).cpu())
    guesses = torch.cat(tokens)
    refs = labels.cpu()
    confusion = Counter((int(target), int(predicted)) for target, predicted in zip(refs, guesses, strict=True))
    return {"correct": int((guesses == refs).sum()), "total": len(refs), "confusion": {
        f"{CLASSES[a]}→{CLASSES[b]}": number for (a, b), number in sorted(confusion.items())
    }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=927)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if min(args.batch, args.steps) < 1:
        parser.error("positive batch and training length required")
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed + 1)
    train, validation, test = (arrays(args.frames, partition, args.device)
                               for partition in ("train", "validation", "test"))
    model = DuplexVideoEncoder(classes=len(CLASSES)).to(args.device)
    optimize = torch.optim.AdamW(model.parameters(), lr=.00065, fused=args.device == "cuda")
    args.output.mkdir(parents=True)
    checkpoint = args.output / "temporal.pt"
    best = 0
    log = []
    start = perf_counter()
    for step in range(1, args.steps + 1):
        subset = torch.randint(len(train[0]), (args.batch,), generator=rng).to(args.device)
        _, logits = model(augment(train[0][subset], rng, args.device))
        loss = F.cross_entropy(logits, train[1][subset])
        optimize.zero_grad(set_to_none=True)
        loss.backward()
        optimize.step()
        if step % 100 == 0 or step in (1, args.steps):
            model.eval()
            validate = score(model, validation, args.batch)
            if validate["correct"] > best or step == 1:
                best = validate["correct"]
                pending = checkpoint.with_suffix(".tmp")
                torch.save({"format": FORMAT, "model": model.state_dict(), "labels": CLASSES, "step": step}, pending)
                pending.replace(checkpoint)
            report = {"step": step, "seconds": perf_counter() - start,
                      "loss": float(loss.detach()), "validation": validate}
            log.append(report)
            write_json(args.output / "status.json", {"phase": "running", **report})
            print(step, validate["correct"], "/", validate["total"], flush=True)
            model.train()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model"])
    model.eval()
    status = {
        "format": FORMAT, "phase": "finished", "seed": args.seed, "train": len(train[1]),
        "selected_step": saved["step"], "checkpoint_sha256": file_sha256(checkpoint),
        "data_manifest_sha256": file_sha256(args.frames / "manifest.json"),
        "elapsed_seconds": perf_counter() - start, "validation_history": log,
        "test": score(model, test, args.batch), "static_frame": score(model, test, args.batch, static=True),
        "source": capture(("models/duplex_video.py", "training/train_duplex_video.py",
                           "evaluation/duplex_human_video.py", "scripts/prepare_duplex_video.py")),
    }
    write_json(args.output / "status.json", status)
    print(json.dumps({"test": status["test"], "static_frame": status["static_frame"]}), flush=True)


if __name__ == "__main__":
    main()
