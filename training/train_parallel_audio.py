"""Train block-local speech representations on the repository's acoustic split."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from evaluation.duplex_speech import DATASET_SHA256
from evaluation.provenance import capture
from models.duplex_lm import file_sha256
from models.parallel_audio_codec import AudioConfig, FORMAT, SpeechBlockCodec
from training.train_duplex_acoustic import CLASSES, words as speech_waves
from training.train_duplex_text import write_json


SOURCES = ("models/parallel_audio_codec.py", "training/train_parallel_audio.py",
           "training/train_duplex_acoustic.py", "evaluation/duplex_speech.py")


def spectral_error(reconstruction, target, fft_size):
    window = torch.hann_window(fft_size, device=target.device)
    settings = dict(n_fft=fft_size, hop_length=fft_size // 4, window=window, return_complex=True)
    restored = torch.stft(reconstruction, **settings).abs()
    reference = torch.stft(target, **settings).abs()
    return F.l1_loss(restored.log1p(), reference.log1p())


def objective(restored, raw):
    return F.l1_loss(restored, raw) + sum(
        spectral_error(restored, raw, scale) for scale in (128, 256, 512)
    ) / 3


@torch.inference_mode()
def evaluate(codec, clips, *, baseline=False):
    error, energy, absolute = 0., 0., 0.
    levels = torch.zeros(codec.config.levels, device=clips.device)
    for raw in clips.split(24):
        blocks = codec.frame(raw)
        if baseline:
            restored = codec.spectral_baseline(blocks).flatten(1)
        else:
            code, gain = codec.encode(blocks)
            levels += code.flatten().long().bincount(minlength=codec.config.levels)
            restored = codec.decode(code, gain).flatten(1)
        error += float((restored - raw).square().sum())
        energy += float(raw.square().sum())
        absolute += float((restored - raw).abs().sum())
    snr = torch.tensor(energy / max(error, 1e-12)).log10().item() * 10
    return {"waveform_snr_db": snr, "waveform_mae": absolute / clips.numel(),
            "nonempty_scalar_levels": int((levels > 0).sum()) if not baseline else None,
            "clips": len(clips)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speech", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=3200)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--seed", type=int, default=3889)
    parser.add_argument("--report-every", type=int, default=200)
    args = parser.parse_args()
    if min(args.steps, args.batch, args.report_every) < 1:
        parser.error("expected positive steps, batch, and reporting interval")
    if file_sha256(args.speech) != DATASET_SHA256:
        parser.error("speech source checksum mismatch")
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed + 1)
    spec = AudioConfig()
    codec = SpeechBlockCodec(spec).to(args.device)
    split = {}
    for name, requested in (("train", 125), ("validation", 30), ("test", 45)):
        clips, _ = speech_waves(args.speech, name, requested, args.device)
        usable = clips.size(1) // spec.samples * spec.samples
        split[name] = clips[:, :usable].contiguous()
    optimizer = torch.optim.AdamW(codec.parameters(), lr=.001, fused=args.device == "cuda")
    args.output.mkdir(parents=True)
    final = args.output / "checkpoint.pt"
    start = perf_counter()
    best = float("-inf")
    receipts = args.output / "steps.jsonl"
    with receipts.open("x", buffering=1) as trace:
        for step in range(1, args.steps + 1):
            ids = torch.randint(len(split["train"]), (args.batch,), generator=generator)
            raw = split["train"][ids]
            reconstructed, _, _ = codec(codec.frame(raw))
            loss = objective(reconstructed.flatten(1), raw)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(codec.parameters(), 1.)
            optimizer.step()
            if step == 1 or step % args.report_every == 0 or step == args.steps:
                validation = evaluate(codec, split["validation"])
                metric = {"step": step, "seconds": perf_counter() - start,
                          "loss": float(loss.detach()), "validation": validation}
                trace.write(json.dumps(metric, allow_nan=False) + "\n")
                write_json(args.output / "status.json", {"phase": "running", **metric})
                print(json.dumps(metric), flush=True)
                if validation["waveform_snr_db"] > best:
                    best = validation["waveform_snr_db"]
                    pending = args.output / "checkpoint.tmp"
                    torch.save({"format": FORMAT, "config": asdict(spec), "model": codec.state_dict(),
                                "step": step}, pending)
                    pending.replace(final)
    checkpoint = torch.load(final, weights_only=True, map_location=args.device)
    codec.load_state_dict(checkpoint["model"])
    result = {
        "format": FORMAT, "phase": "finished", "step": checkpoint["step"], "seconds": perf_counter() - start,
        "train_clips": len(split["train"]), "acoustic_labels": list(CLASSES),
        "corpus_sha256": file_sha256(args.speech), "checkpoint_sha256": file_sha256(final),
        "provenance": capture(SOURCES), "test": evaluate(codec, split["test"]),
        "spectral_same_rate": evaluate(codec, split["test"], baseline=True),
    }
    write_json(args.output / "status.json", result)
    print(result)


if __name__ == "__main__":
    main()
