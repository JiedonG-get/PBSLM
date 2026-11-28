"""Train the native near-field encoder on disjoint speakers and matched silence."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from evaluation.duplex_speech import COMMANDS, DATASET_SHA256, speech_scenes
from evaluation.provenance import capture
from models.duplex_acoustic import DuplexAcousticEncoder
from models.duplex_lm import file_sha256
from training.train_duplex_text import write_json


CLASSES = (*COMMANDS, "silence")
FORMAT = "pbslm.duplex_acoustic.v1"


def words(path, split, count, device):
    clips = speech_scenes(path, split, count)
    spans = torch.stack([torch.cat(tuple(step.event.audio for step in item.steps[1:])) for item in clips])
    targets = torch.tensor([CLASSES.index(item.kind.removeprefix("speech_")) for item in clips])
    return spans.to(device), targets.to(device)


def perturb(waves, rng):
    b, n = waves.shape
    draw = torch.rand((b, 2), generator=rng).to(waves.device)
    shift = (draw[:, 0] * 1800 - 900).long()
    margin = torch.arange(n, device=waves.device)[None, :] - shift[:, None]
    padded = waves.gather(dim=1, index=margin.clamp(min=0, max=n - 1))
    padded = padded * ((margin >= 0) & (margin < n))
    noise = torch.randn((b, n), generator=rng).to(waves.device) * .012
    return (padded * (.45 + draw[:, 1:2]) + noise).clamp(-1.0, 1.0)


@torch.inference_mode()
def score(model, waves, labels, *, batch):
    predicted = torch.cat([model(row)[1].argmax(dim=-1) for row in waves.split(batch)])
    reference_stop = labels == CLASSES.index("stop")
    detected_stop = predicted == CLASSES.index("stop")
    matching = predicted == labels
    breakdown = Counter((int(x), int(y)) for x, y in zip(labels, predicted, strict=True))
    return {
        "correct": int(matching.sum()), "total": len(labels),
        "stop_correct": int((reference_stop & detected_stop).sum()), "stop_total": int(reference_stop.sum()),
        "false_stops": int((~reference_stop & detected_stop).sum()), "non_stop_total": int((~reference_stop).sum()),
        "confusion": {f"{CLASSES[x]}→{CLASSES[y]}": count for (x, y), count in sorted(breakdown.items())},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speech", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--seed", type=int, default=4631)
    args = parser.parse_args()
    if min(args.steps, args.batch) < 1 or file_sha256(args.speech) != DATASET_SHA256:
        parser.error("valid speech corpus and positive training dimensions required")
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed + 1)
    src, labels = words(args.speech, "train", 480, args.device)
    val, val_labels = words(args.speech, "validation", 40, args.device)
    test, test_labels = words(args.speech, "test", 63, args.device)
    model = DuplexAcousticEncoder(classes=len(CLASSES)).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0005, fused=args.device == "cuda")
    args.output.mkdir(parents=True)
    best = None
    history = []
    began = perf_counter()
    checkpoint = args.output / "acoustic.pt"
    for step in range(1, args.steps + 1):
        indices = torch.randint(len(src), (args.batch,), generator=gen).to(args.device)
        wav = perturb(src[indices], gen)
        noise = torch.randn((max(1, args.batch // 6), model.samples), generator=gen).to(args.device) * .02
        targets = torch.cat((labels[indices], torch.full((len(noise),), CLASSES.index("silence"), device=args.device)))
        _, prediction = model(torch.cat((wav, noise)))
        objective = F.cross_entropy(prediction, targets)
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == args.steps:
            model.eval()
            evaluation = score(model, val, val_labels, batch=args.batch)
            key = (evaluation["correct"], evaluation["stop_correct"] - evaluation["false_stops"])
            if best is None or key > best:
                pending = checkpoint.with_suffix(".tmp")
                torch.save({"format": FORMAT, "classes": CLASSES, "weights": model.state_dict(), "step": step}, pending)
                pending.replace(checkpoint)
                best = key
            report = {"step": step, "loss": float(objective), "validation": evaluation,
                      "seconds": perf_counter() - began}
            print(step, report["seconds"], key, flush=True)
            history.append(report)
            write_json(args.output / "status.json", {"phase": "running", **report})
            model.train()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["weights"])
    model.eval()
    report = {
        "format": FORMAT, "phase": "finished", "model_sha256": file_sha256(checkpoint),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "seed": args.seed, "selected_step": state["step"], "steps": args.steps, "seconds": perf_counter() - began,
        "test": score(model, test, test_labels, batch=args.batch), "validation_history": history,
        "corpus_sha256": DATASET_SHA256, "train_recordings": len(src), "device": args.device,
        "provenance": capture(("training/train_duplex_acoustic.py", "models/duplex_acoustic.py",
                               "evaluation/duplex_speech.py")),
    }
    write_json(args.output / "status.json", report)
    print(report["test"], flush=True)


if __name__ == "__main__":
    main()
