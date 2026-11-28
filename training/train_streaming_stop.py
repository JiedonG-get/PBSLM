"""Fit stop decisions to rolling speech windows with disjoint-speaker evaluation."""

import argparse
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from evaluation.calibrate_duplex_stop import count, select, streams
from evaluation.duplex_speech import DATASET_SHA256
from evaluation.provenance import capture
from models.duplex_lm import file_sha256
from models.streaming_stop import FORMAT, StreamingStop
from training.train_duplex_acoustic import CLASSES, perturb, words
from training.train_duplex_text import write_json


SOURCES = ("models/streaming_stop.py", "training/train_streaming_stop.py", "evaluation/calibrate_duplex_stop.py",
           "evaluation/duplex_speech.py", "models/duplex_acoustic.py")


def rolling(waves, offsets):
    position = torch.arange(waves.size(1), device=waves.device)[None] + offsets[:, None]
    selected = waves.gather(1, position.clamp(0, waves.size(1) - 1))
    return selected * ((position >= 0) & (position < waves.size(1)))


@torch.inference_mode()
def evidence(model, windows, device):
    probabilities = torch.cat([model(chunk.to(device))[1].sigmoid().cpu().flatten()
                               for chunk in windows.flatten(0, 1).split(64)])
    return probabilities.reshape(windows.shape[:2])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speech", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--seed", type=int, default=91063)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if file_sha256(args.speech) != DATASET_SHA256 or min(args.steps, args.batch) < 1 or args.batch % 2:
        parser.error("use the pinned corpus, positive steps and an even batch")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed + 1)
    train, labels = words(args.speech, "train", 480, args.device)
    stop_rows = (labels == CLASSES.index("stop")).nonzero().flatten().cpu()
    background_rows = (labels != CLASSES.index("stop")).nonzero().flatten().cpu()
    validation, validation_labels = streams(args.speech, "validation", 40)
    model = StreamingStop().to(args.device)
    base = torch.load(args.base, map_location="cpu", weights_only=True)
    if tuple(base["classes"]) != CLASSES:
        raise ValueError("base speech vocabulary differs")
    model.acoustic.load_state_dict(base["weights"])
    # The earlier word-classification head has no role in the binary decision.
    for parameter in model.acoustic.words.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=.0003)
    settings = {"speech_sha256": DATASET_SHA256, "base_sha256": file_sha256(args.base),
                "seed": args.seed, "steps": args.steps, "batch": args.batch,
                "positive_window_energy_fraction": .65, "provenance": capture(SOURCES)}
    write_json(args.output / "run.json", settings)
    best = None
    began = perf_counter()
    history = []
    for step in range(1, args.steps + 1):
        chosen = torch.cat((stop_rows[torch.randint(len(stop_rows), (args.batch // 2,), generator=generator)],
                            background_rows[torch.randint(len(background_rows), (args.batch // 2,), generator=generator)]))
        waveform = train[chosen.to(args.device)]
        windows = torch.randint(0, 7, (args.batch,), generator=generator).to(args.device)
        offsets = (windows - 3) * 4096
        visible = rolling(waveform, offsets)
        fraction = visible.square().sum(-1) / waveform.square().sum(-1).clamp_min(1e-8)
        targets = (labels[chosen.to(args.device)] == CLASSES.index("stop")) & (fraction >= .65)
        augmented = perturb(visible, generator)
        output = model(augmented)[1].flatten()
        loss = F.binary_cross_entropy_with_logits(output, targets.float())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == args.steps:
            model.eval()
            selected = select(evidence(model, validation, args.device), validation_labels)
            key = (selected["correct_stops"], -selected["false_stops"])
            if best is None or key > best:
                best = key
                torch.save({"format": FORMAT, "model": model.state_dict(), "step": step,
                            "settings": settings, "validation": selected}, args.output / "best.tmp")
                (args.output / "best.tmp").replace(args.output / "best.pt")
            entry = {"step": step, "seconds": perf_counter() - began, "train_loss": float(loss),
                     "validation": selected, "best_score": best}
            history.append(entry)
            write_json(args.output / "status.json", {"phase": "running", **entry})
            with (args.output / "metrics.jsonl").open("a", encoding="utf-8") as metrics:
                import json

                metrics.write(json.dumps(entry, allow_nan=False) + "\n")
            print(entry, flush=True)
            model.train()
    payload = torch.load(args.output / "best.pt", map_location=args.device, weights_only=True)
    model.load_state_dict(payload["model"])
    model.eval()
    testing, test_labels = streams(args.speech, "test", 63)
    test = count(evidence(model, testing, args.device), test_labels, payload["validation"]["threshold"])
    report = {"phase": "finished", "checkpoint_sha256": file_sha256(args.output / "best.pt"),
              "checkpoint_bytes": (args.output / "best.pt").stat().st_size, "selected_step": payload["step"],
              "validation": payload["validation"], "test": test, "settings": settings,
              "seconds": perf_counter() - began}
    write_json(args.output / "report.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
