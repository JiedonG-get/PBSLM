"""Calibrate native stop evidence on held-out speakers over a rolling microphone window."""

import argparse
from pathlib import Path

import torch

from evaluation.duplex_speech import DATASET_SHA256, speech_scenes
from evaluation.provenance import capture
from models.duplex_acoustic import DuplexAcousticEncoder
from models.duplex_lm import file_sha256
from training.train_duplex_acoustic import CLASSES, FORMAT
from training.train_duplex_text import write_json


def streams(path, split, clips_per_command):
    corpus = speech_scenes(path, split, clips_per_command)
    padding = torch.zeros_like(corpus[0].steps[1].event.audio)
    waves, labels = [], []
    for recording in corpus:
        waveform = [part.event.audio for part in recording.steps[1:]]
        timeline = [padding] * 3 + waveform + [padding] * 3
        windows = torch.stack([torch.cat(timeline[end:end + 4]) for end in range(7)])
        waves.append(windows)
        labels.append(recording.kind == "speech_stop")
    return torch.stack(waves), torch.tensor(labels)


@torch.inference_mode()
def evidence(model, waves, device):
    predictions = []
    for window in waves.flatten(0, 1).split(64):
        logits = model(window.to(device))[1].float()
        probabilities = logits.sigmoid().flatten() if logits.size(-1) == 1 else logits.softmax(-1)[:, CLASSES.index("stop")]
        predictions.append(probabilities.cpu())
    posterior = torch.cat(predictions)
    return posterior.reshape(waves.shape[:2])


def count(probabilities, labels, threshold):
    triggered = probabilities >= threshold
    detected = triggered.any(dim=1)
    first = triggered.int().argmax(dim=1)
    valid = labels & detected
    return {
        "threshold": threshold, "positive": int(labels.sum()), "negative": int((~labels).sum()),
        "correct_stops": int(valid.sum()), "false_stops": int((~labels & detected).sum()),
        "median_window_to_stop": int(first[valid].median()) + 1 if valid.any() else None,
        "early_stops": int((valid & (first < 3)).sum()),
    }


def select(probabilities, labels):
    thresholds = [value / 100 for value in range(40, 100)] + [0.995, 0.999, 1.001]
    measurements = [count(probabilities, labels, threshold) for threshold in thresholds]
    qualified = [entry for entry in measurements if entry["false_stops"] * 100 <= entry["negative"] * 2]
    return max(qualified, key=lambda entry: (entry["correct_stops"], -entry["false_stops"], -entry["threshold"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--speech", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.output.exists() or file_sha256(args.speech) != DATASET_SHA256:
        parser.error("provide the pinned speech archive and a new output path")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if ckpt["format"] != FORMAT or ckpt["classes"] != CLASSES:
        raise ValueError("native acoustic checkpoint is incompatible")
    model = DuplexAcousticEncoder(classes=len(CLASSES))
    model.load_state_dict(ckpt["weights"])
    model.to(args.device).eval()
    val_x, val_y = streams(args.speech, "validation", 40)
    test_x, test_y = streams(args.speech, "test", 63)
    val_prob = evidence(model, val_x, args.device)
    test_prob = evidence(model, test_x, args.device)
    selected = select(val_prob, val_y)
    result = {
        "format": "pbslm.duplex_stop_calibration.v1", "checkpoint_sha256": file_sha256(args.checkpoint),
        "speech_source_sha256": DATASET_SHA256, "validation": selected,
        "test": count(test_prob, test_y, selected["threshold"]),
        "test_at_point_five": count(test_prob, test_y, .5), "window_seconds": .256,
        "provenance": capture(("evaluation/calibrate_duplex_stop.py", "models/duplex_acoustic.py")),
    }
    write_json(args.output, result)
    print(result["validation"], result["test"], result["test_at_point_five"])


if __name__ == "__main__":
    main()
