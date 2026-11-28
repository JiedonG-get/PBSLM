"""Train a native controller to listen to speech and generate speech while seeing."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
import math
from pathlib import Path
from time import perf_counter
import wave

import torch
from torch.nn import functional as F

from evaluation.duplex_speech import DATASET_SHA256
from evaluation.parallel_speech import (
    CLASSES, OUTPUT_WORDS, STOP_EVENT, VOICE_START, canonical_outputs, episodes, load_codec,
    normalized_similarity, voice_examples,
)
from evaluation.parallel_speech import AcousticEvents
from evaluation.parallel_stream_fixtures import vocabulary
from evaluation.provenance import capture
from models.duplex_acoustic import DuplexAcousticEncoder
from models.duplex_lm import file_sha256, load_checkpoint, save_checkpoint
from models.parallel_stream import StreamConfig, StreamModel
from runtime.duplex_tokens import DuplexTokenizer
from runtime.parallel_stream import STOP
from training.train_duplex_acoustic import CLASSES as ACOUSTIC_LABELS
from training.train_duplex_text import write_json
from training.train_parallel_stream import scores


SOURCES = (
    "models/parallel_stream.py", "models/parallel_audio_codec.py", "models/duplex_acoustic.py",
    "training/train_parallel_speech.py", "training/train_parallel_stream.py",
    "evaluation/parallel_speech.py", "evaluation/duplex_speech.py", "runtime/parallel_stream.py",
)


def objective(model, batch, feedback, *, action_weights=None, commands=None):
    predictions = scores(model, batch, feedback=feedback)
    action = F.cross_entropy(predictions["action"].flatten(0, 1), batch.action.flatten(), weight=action_weights)
    emit = F.binary_cross_entropy_with_logits(predictions["emit"], batch.output_present.float())
    think = F.binary_cross_entropy_with_logits(predictions["think"], batch.think.float())
    text, audio, vision = batch.output_present.unbind(dim=-1)
    token_loss = F.cross_entropy(
        predictions["text"][text], batch.output_text[text], reduction="sum",
    ) / text.sum().clamp_min(1)
    sound_loss = (predictions["audio"] - batch.output_audio).square().mean(-1)[audio].sum() / audio.sum().clamp_min(1)
    vision_loss = (predictions["vision"] - batch.output_vision.flatten(2)).square().mean(-1)[vision].sum() / vision.sum().clamp_min(1)
    loss = action + emit + .3 * think + token_loss + 20 * sound_loss + 4 * vision_loss
    if "interruption" in predictions and commands is not None:
        acoustic = predictions["interruption"]
        target = torch.zeros_like(acoustic)
        target[STOP_EVENT] = commands == CLASSES.index("stop")
        loss = loss + F.binary_cross_entropy_with_logits(acoustic, target, pos_weight=acoustic.new_tensor(4.))
    return loss


@torch.inference_mode()
def measure(model, data, codec, narrator, recognizer, *, masked=None):
    batch, sides, commands, active = data
    predictions = scores(model, batch, inference=True, close_port=masked)
    actions = predictions["action"].argmax(-1)
    willing = torch.isin(actions, actions.new_tensor((1, 2, 3)))
    enabled = willing[..., None] & (predictions["emit"] >= 0)
    spoken = enabled[..., 1]
    stop = batch.action == STOP
    false_stop = ~stop & (actions == STOP)
    correct_text = (predictions["text"].argmax(-1) == batch.output_text) & enabled[..., 0]
    target_audio = narrator[sides].clone()
    audible = predictions["audio"][VOICE_START:STOP_EVENT + 1].transpose(0, 1)
    waveform = codec.decode(audible.contiguous()).flatten(1)
    waveform *= spoken[VOICE_START:STOP_EVENT + 1].T.repeat_interleave(codec.samples, dim=1)
    target = codec.decode(target_audio).flatten(1)
    uninterrupted = active & (commands != CLASSES.index("stop"))
    padded = F.pad(waveform, (0, recognizer.samples - waveform.shape[-1]))
    word = recognizer(padded)[1].argmax(-1)
    expected_word = sides.new_tensor([ACOUSTIC_LABELS.index(name) for name in OUTPUT_WORDS])[sides]
    reference = F.pad(target, (0, recognizer.samples - target.shape[-1]))
    matched = recognizer(reference)[1].argmax(-1) == expected_word
    similarity = normalized_similarity(waveform, target)
    silence = ~batch.output_present[..., 1]
    voice_arrived = batch.present[..., 3]
    selected = {
        "actions": int((actions == batch.action).sum()), "action_ticks": actions.numel(),
        "stop_hits": int(((actions == STOP) & stop).sum()), "requested_stops": int(stop.sum()),
        "false_stops": int(false_stop.sum()), "false_audio_emissions": int((spoken & silence).sum()),
        "correct_text": int((correct_text & batch.output_present[..., 0]).sum()),
        "text_opportunities": int(batch.output_present[..., 0].sum()),
        "heard_word_correct": int(((word == expected_word) & uninterrupted).sum()),
        "reference_word_correct": int((matched & uninterrupted).sum()),
        "uninterrupted_outputs": int(uninterrupted.sum()),
        "mean_waveform_cosine": float(similarity[uninterrupted].mean()),
        "thinking_while_emitting_and_listening": int(((predictions["think"] >= 0) & spoken & voice_arrived).sum()),
        "audio_while_listening": int((spoken & voice_arrived).sum()),
    }
    return selected, waveform, uninterrupted & (word == expected_word)


def tensor_dataset(voices, narrator, model, symbols, batch, seed, device, *, held_out):
    data = episodes(
        voices, narrator, torch.Generator().manual_seed(seed), batch, model.config.image_side, symbols,
        held_out=held_out,
    )
    return tuple(value.to(device) for value in data)


def speech_model(base, tokenizer_path, vocab, width, audio_bins, microphone_context=0):
    if base is None:
        return StreamModel(StreamConfig(vocab, width=width, depth=3, audio_bins=audio_bins, port_version=2,
                                        microphone_context=microphone_context))
    original, metadata = load_checkpoint(base, tokenizer_path)
    if not isinstance(original, StreamModel) or metadata["stage"] != "text" or original.config.port_version != 1:
        raise ValueError("expected a native text pretraining checkpoint")
    model = StreamModel(replace(original.config, audio_bins=audio_bins, port_version=2,
                                microphone_context=microphone_context))
    state = original.state_dict()
    gains = model.port_gain.detach().clone()
    gains[:3] = state["port_gain"]
    state["port_gain"] = gains
    expected = {"voice.weight", "emit.weight", "emit.bias", "memory_value.weight"}
    if microphone_context:
        expected |= {name for name in model.state_dict() if name.startswith("interruption.")}
    if original.config.audio_bins != audio_bins:
        expanded = {"audio.weight", "audio_out.weight", "audio_out.bias"}
        for key in expanded:
            del state[key]
        expected |= expanded
    missing, unexpected = model.load_state_dict(state, strict=False)
    if set(missing) != expected or unexpected:
        raise ValueError("text pretraining checkpoint does not match speech architecture")
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speech", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--codec", type=Path, required=True)
    parser.add_argument("--scorer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=4290)
    parser.add_argument("--stop-weight", type=float, default=1.0)
    parser.add_argument("--microphone-context", type=int, default=0)
    args = parser.parse_args()
    if min(args.steps, args.width, args.batch) < 1 or file_sha256(args.speech) != DATASET_SHA256:
        parser.error("positive training dimensions and the verified speech archive are required")
    if not math.isfinite(args.stop_weight) or args.stop_weight < 1:
        parser.error("stop weight must be finite and at least one")
    device = args.device
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed + 1)
    feedback_rng = torch.Generator().manual_seed(args.seed + 2)
    tok = DuplexTokenizer.load(args.tokenizer)
    dictionary = vocabulary(tok)
    symbols = (dictionary["signal"], dictionary["quiet"], tok.encode("L")[0], tok.encode("R")[0])
    codec = AcousticEvents(load_codec(args.codec, device))
    recognizer_payload = torch.load(args.scorer, weights_only=True, map_location="cpu")
    if tuple(recognizer_payload["classes"]) != ACOUSTIC_LABELS:
        raise ValueError("independent acoustic scorer uses different classes")
    recognizer = DuplexAcousticEncoder(classes=len(ACOUSTIC_LABELS))
    recognizer.load_state_dict(recognizer_payload["weights"])
    recognizer = recognizer.to(device).eval()
    available = {}
    split_identities = {}
    for split, limit in (("train", 140), ("validation", 30), ("test", 42)):
        available[split], identities = voice_examples(args.speech, codec, split, limit)
        split_identities[split] = sha256(json.dumps(identities, sort_keys=True).encode()).hexdigest()
    narrator = canonical_outputs(available["train"])
    model = speech_model(args.base, args.tokenizer, tok.vocab_size, args.width, codec.width,
                         args.microphone_context).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, fused=device == "cuda")
    action_weights = torch.ones(model.action.out_features, device=device)
    action_weights[STOP] = args.stop_weight
    args.output.mkdir(parents=True)
    tokenizer_sha = file_sha256(args.tokenizer)
    settings = {
        "initialization": file_sha256(args.base) if args.base is not None else "random",
        "seed": args.seed, "steps": args.steps,
        "stop_weight": args.stop_weight,
        "microphone_context": args.microphone_context,
        "codec_sha256": file_sha256(args.codec), "scorer_sha256": file_sha256(args.scorer),
        "corpus_sha256": DATASET_SHA256, "speaker_disjoint_split_sha256": split_identities,
        "tokenizer_sha256": tokenizer_sha, "provenance": capture(SOURCES),
    }
    validation = tensor_dataset(available["validation"], narrator, model, symbols, 96, 52211, device, held_out=False)
    narrator_ref = narrator.to(device)
    place = args.output / "checkpoint.pt"
    start = perf_counter()
    best_score = None
    with (args.output / "steps.jsonl").open("x", buffering=1) as log:
        for step in range(1, args.steps + 1):
            batch, _, commands, _ = episodes(available["train"], narrator, rng, args.batch,
                                              model.config.image_side, symbols)
            batch = batch.to(device)
            feedback = (torch.rand(args.batch, generator=feedback_rng).to(device) < .8 * min(1., step / 350.))
            loss = objective(model, batch, feedback, action_weights=action_weights, commands=commands.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            if step == 1 or step % 150 == 0 or step == args.steps:
                valid, _, _ = measure(model, validation, codec, narrator_ref, recognizer)
                row = {"step": step, "seconds": perf_counter() - start, "loss": float(loss.detach()),
                       "validation": valid}
                log.write(json.dumps(row, allow_nan=False) + "\n")
                print(json.dumps(row, allow_nan=False), flush=True)
                if args.stop_weight == 1:
                    score = (valid["actions"] + valid["stop_hits"] * 2, valid["heard_word_correct"])
                else:
                    stop_f1 = 2 * valid["stop_hits"] / max(
                        1, valid["requested_stops"] + valid["stop_hits"] + valid["false_stops"],
                    )
                    score = (stop_f1, valid["actions"], valid["heard_word_correct"])
                if best_score is None or score > best_score:
                    best_score = score
                    save_checkpoint(place, model, tokenizer_sha256=tokenizer_sha, stage="parallel-speech",
                                    progress=row, optimizer=optimizer, rng=rng, settings=settings)
                write_json(args.output / "status.json", {"phase": "running", **row})
    selected = torch.load(place, map_location=device, weights_only=True)
    model.load_state_dict(selected["state_dict"])
    test = tensor_dataset(available["test"], narrator, model, symbols, 160, 51535, device, held_out=True)
    full, waveform, succeeds = measure(model, test, codec, narrator_ref, recognizer)
    evidence = {}
    for label, axis in (("without_microphone", 3), ("without_image", 2)):
        evidence[label], _, _ = measure(model, test, codec, narrator_ref, recognizer, masked=axis)
    examples = succeeds.nonzero().flatten()[:6]
    if len(examples):
        recording = waveform[examples].cpu().clamp(-1, 1).mul(32767).round().to(torch.int16).numpy().astype("<i2")
        with wave.open(str(args.output / "generated-words.wav"), "wb") as container:
            container.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            container.writeframes(recording.tobytes())
    summary = {"phase": "finished", "selected_step": selected["progress"]["step"], "seconds": perf_counter() - start,
               "checkpoint_sha256": file_sha256(place), "settings": settings,
               "test": {"full": full, **evidence}, "recorded_example_indices": examples.cpu().tolist()}
    write_json(args.output / "status.json", summary)
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
