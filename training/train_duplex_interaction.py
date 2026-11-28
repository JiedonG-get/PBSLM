"""Train native action, audiovisual, and interleaved language prediction."""

import argparse
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
import json

import torch
from torch.nn import functional as F

from evaluation.duplex_human_video import human_video_scenes
from evaluation.duplex_motion import motion_scene
from evaluation.duplex_scenarios import scene, scene_digest
from evaluation.duplex_spoken_view import spoken_view_scenes
from evaluation.duplex_speech import DATASET_SHA256, speech_scenes
from evaluation.duplex_timing_training import jitter_scene, load_playback, mix_playback
from evaluation.duplex_triple import triple_scenes
from evaluation.duplex_watch import watch_scene
from evaluation.provenance import capture
from models.duplex_acoustic import DuplexAcousticEncoder
from models.duplex_lm import CopyHead, DuplexLM, file_sha256, load_checkpoint, save_checkpoint
from models.duplex_video import DuplexVideoEncoder
from runtime.duplex import ACTIONS, LANGUAGES, START_SPEECH, THINK_EVERY, Pulse, frame_history
from runtime.duplex_tokens import END, INPUT, INTERRUPT, PAD, REVISE, START, THINK, DuplexTokenizer
from training.train_duplex_acoustic import CLASSES as ACOUSTIC_CLASSES, FORMAT as ACOUSTIC_FORMAT
from training.train_duplex_text import TextBatches, loss, write_json
from training.train_duplex_video import CLASSES as VIDEO_CLASSES, FORMAT as VIDEO_FORMAT


SOURCES = (
    "models/duplex_acoustic.py", "models/duplex_lm.py", "models/duplex_video.py", "runtime/duplex.py", "runtime/duplex_tokens.py",
    "training/train_duplex_acoustic.py", "training/train_duplex_interaction.py", "training/train_duplex_text.py", "evaluation/duplex_scenarios.py",
    "runtime/duplex_media.py", "evaluation/duplex_human_video.py", "evaluation/duplex_speech.py", "evaluation/duplex_spoken_view.py", "evaluation/duplex_motion.py", "evaluation/duplex_watch.py", "evaluation/duplex_triple.py", "evaluation/duplex_timing_training.py",
)
IGNORE = -100


@dataclass(frozen=True)
class Example:
    tokens: list
    words: dict
    routes: dict
    frames: dict
    audio: dict
    voice: dict
    observed: list
    alignment: dict


def encode_scene(item, tokenizer, *, learned_thoughts=False, sensory_only=False,
                 acoustic_context=False, visual_transition=False, temporal_video=False, frame_columns=False):
    tokens = [START, LANGUAGES[item.language]]
    words, routes, frames, audio, voice = {}, {}, {}, {}, {}
    near_field = []
    recent_frames = ()
    video_width = DuplexVideoEncoder.frame_count if temporal_video else 2 if visual_transition else 0
    observed = [0, 0]
    alignment = {}
    committed_since_thought = 0
    for step in item.steps:
        if isinstance(step.event, Pulse):
            ids, frame_inputs, audio_inputs = step.event.wire(tokenizer, frame_columns=frame_columns)
            for index, frame in frame_inputs.items():
                if video_width:
                    recent_frames, frame = frame_history(recent_frames, frame, video_width)
                frames[len(tokens) + index] = frame
            audio.update({len(tokens) + index: value for index, value in audio_inputs.items()})
            if acoustic_context and step.event.voice is not None:
                near_field = [*near_field[-3:], step.event.voice]
                padding = [torch.zeros_like(step.event.voice)] * (4 - len(near_field))
                voice[len(tokens) + max(audio_inputs)] = torch.cat(padding + near_field)
            tokens.extend(ids)
            if step.event.text:
                text_start = next(index for index in range(len(ids) - 1, -1, -1) if ids[index] == INPUT) + 1
                observed.extend([0] * text_start + ids[text_start:-1] + [0])
            else:
                observed.extend([0] * len(ids))
            routes[len(tokens) - 1] = ACTIONS.index(step.action)
        tokens.append(step.action)
        if step.action in (*START_SPEECH, INTERRUPT):
            committed_since_thought = 0
        if sensory_only:
            observed.append(0)
            continue
        encoded = tokenizer.encode_with_offsets(step.words)
        answer_ids = encoded.ids
        first_source = None
        first_output = None
        if step.fact and "|" not in step.fact and (char_start := step.words.find(step.fact)) >= 0:
            char_end = char_start + len(step.fact)
            intersects = [i for i, (start, end) in enumerate(encoded.offsets)
                          if start < char_end and end > char_start]
            if intersects:
                first_output, last_output = intersects[0], intersects[-1]
                span = answer_ids[first_output:last_output + 1]
                # The most recent matching ingress span takes precedence over older copies.
                first_source = next((offset for offset in range(len(observed) - len(span), -1, -1)
                                     if observed[offset:offset + len(span)] == span), None)
        expects_comparison = step.action == REVISE or item.kind.startswith(("fusion", "motion_"))
        for index, token in enumerate(answer_ids):
            deliberate = learned_thoughts and index == 0 and expects_comparison
            if committed_since_thought >= THINK_EVERY or deliberate:
                if learned_thoughts:
                    words[len(tokens) - 1] = THINK
                tokens.append(THINK)
                committed_since_thought = 0
            words[len(tokens) - 1] = token
            if first_source is not None and first_output <= index <= last_output:
                alignment[len(tokens) - 1] = first_source + index - first_output
            tokens.append(token)
            committed_since_thought += 1
        if step.complete:
            if committed_since_thought >= THINK_EVERY and not learned_thoughts:
                tokens.append(THINK)
            words[len(tokens) - 1] = END
            tokens.append(END)
            committed_since_thought = 0
        observed.extend([0] * (len(tokens) - len(observed)))
    return Example(tokens, words, routes, frames, audio, voice, observed, alignment)


def batchify(examples, device, window):
    width = max(len(example.tokens) for example in examples)
    if width > window:
        raise ValueError(f"scene has {width} tokens and exceeds the {window}-token training window")
    tokens = torch.full((len(examples), width), PAD, dtype=torch.long)
    words = torch.full_like(tokens, IGNORE)
    observed = torch.zeros_like(tokens)
    alignment = torch.full_like(tokens, IGNORE)
    routes = torch.full_like(tokens, IGNORE)
    frames, audio, voice = {}, {}, {}
    for index, item in enumerate(examples):
        tokens[index, :len(item.tokens)] = torch.tensor(item.tokens)
        observed[index, :len(item.observed)] = torch.tensor(item.observed)
        for offset, label in item.words.items():
            words[index, offset] = label
        for offset, position in item.alignment.items():
            alignment[index, offset] = position
        for offset, label in item.routes.items():
            routes[index, offset] = label
        frames.update({index * width + offset: tensor for offset, tensor in item.frames.items()})
        audio.update({index * width + offset: tensor for offset, tensor in item.audio.items()})
        voice.update({index * width + offset: tensor for offset, tensor in item.voice.items()})

    def media(items, *, pixels):
        if not items:
            return None
        positions = torch.tensor(tuple(items), device=device)
        raw = torch.stack(tuple(items.values())).to(device)
        return positions, raw.float() / 255.0 if pixels else raw

    return (tokens.to(device), words.to(device), routes.to(device), observed.to(device), alignment.to(device),
            media(frames, pixels=True), media(audio, pixels=False), media(voice, pixels=False))


def objective(model, examples, device, *, action_weight, copy_weight=0.0, route_examples=None):
    tokens, words, routes, observed, alignment, frames, audio, voice = batchify(examples, device, model.config.window)
    with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
        hidden, _ = model.encode(tokens, frames=frames, audio=audio, voice=voice)
        spoken = words != IGNORE
        scored = routes != IGNORE
        word_hidden = hidden[spoken]
        if model.config.response_context:
            at = torch.arange(tokens.size(1), device=device)
            anchors = torch.isin(tokens, tokens.new_tensor(START_SPEECH))
            index = torch.where(anchors, at, -1).cummax(dim=-1).values
            stream, position = spoken.nonzero(as_tuple=True)
            context = hidden[stream, index[stream, position].clamp_min(0)]
            present = index[stream, position] >= 0
            word_hidden = torch.where(present[:, None], model.response_features(word_hidden, context), word_hidden)
        logits = model.logits(word_hidden)
        main_labels = routes[scored]
        event_labels = main_labels
        stop_scores = None
        if route_examples is not None:
            route_tokens, _, routes, _, _, route_frames, route_audio, route_voice = batchify(
                route_examples, device, model.config.window,
            )
            route_hidden, _ = model.encode(route_tokens, frames=route_frames, audio=route_audio, voice=route_voice)
            route_scored = routes != IGNORE
            event_labels = routes[route_scored]
            if model.stop_head is not None:
                stop_scores = model.stop_head(route_hidden[route_scored]).squeeze(-1)
                actions = model.action_head(hidden[scored])
            else:
                actions = model.action_head(route_hidden[route_scored])
        else:
            actions = model.action_head(hidden[scored])
        pointer_loss = logits.new_zeros(())
        if model.copy is not None:
            stream, at = spoken.nonzero(as_tuple=True)
            distance = at[:, None] - torch.arange(tokens.shape[1], device=device)
            source = observed[stream]
            valid = (source != 0) & (distance >= 0) & (distance < model.config.copy_window)
            prediction = model.copy(word_hidden, logits, model.copy.key(hidden)[stream], source, valid,
                                    return_alignment=copy_weight > 0)
            if copy_weight > 0:
                logits, attention = prediction
                target = alignment[spoken]
                supervised = target >= 0
                selected = attention[supervised, target[supervised]]
                pointer_loss = -selected.clamp_min(1e-30).log().sum() / supervised.sum().clamp(min=1)
            else:
                logits = prediction
        # Low-frequency batches can contain only silence scenarios.
        lm_loss = F.cross_entropy(logits, words[spoken], reduction="sum") / spoken.sum().clamp(min=1)
        prediction = actions.argmax(-1)
        if stop_scores is None:
            route_loss = F.cross_entropy(actions, event_labels)
        else:
            stop = event_labels == ACTIONS.index(INTERRUPT)
            other = main_labels != ACTIONS.index(INTERRUPT)
            contextual = F.cross_entropy(actions[other], main_labels[other], reduction="sum") / other.sum().clamp(min=1)
            target = stop.float()
            cost = F.binary_cross_entropy_with_logits(stop_scores, target, pos_weight=target.new_tensor(9.0))
            route_loss = contextual + cost
            prediction = torch.where(stop_scores > 0, ACTIONS.index(INTERRUPT), prediction)
    with torch.no_grad():
        correct = int((prediction == event_labels).sum())
        count = len(event_labels)
    return lm_loss + action_weight * route_loss + copy_weight * pointer_loss, (float(lm_loss), float(route_loss), correct, count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--batch", type=int, default=20)
    parser.add_argument("--train-scenes", type=int, default=5200)
    parser.add_argument("--validation-scenes", type=int, default=260)
    parser.add_argument("--lr", type=float, default=0.00015)
    parser.add_argument("--action-weight", type=float, default=0.9)
    parser.add_argument("--text-replay-weight", type=float, default=0.30)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--snapshots", type=int, nargs="*", default=())
    parser.add_argument("--seed", type=int, default=773)
    parser.add_argument("--copy", action="store_true")
    parser.add_argument("--copy-weight", type=float, default=0.0)
    parser.add_argument("--diversified", action="store_true")
    parser.add_argument("--human-video", type=Path)
    parser.add_argument("--motion-train", type=int, default=0)
    parser.add_argument("--motion-validation", type=int, default=0)
    parser.add_argument("--watch-train", type=int, default=0)
    parser.add_argument("--watch-validation", type=int, default=0)
    parser.add_argument("--speech", type=Path)
    parser.add_argument("--spoken-interruptions", action="store_true")
    parser.add_argument("--paired-spoken-view", action="store_true")
    parser.add_argument("--spoken-view-train", type=int, default=0)
    parser.add_argument("--spoken-view-validation", type=int, default=0)
    parser.add_argument("--triple-train", type=int, default=0)
    parser.add_argument("--triple-validation", type=int, default=0)
    parser.add_argument("--varied-briefs", action="store_true")
    parser.add_argument("--jitter-output", action="store_true")
    parser.add_argument("--jitter-playback", type=Path)
    parser.add_argument("--sensory-policy", action="store_true")
    parser.add_argument("--split-stop", action="store_true")
    parser.add_argument("--native-acoustic", type=Path)
    parser.add_argument("--visual-transition", action="store_true")
    parser.add_argument("--response-context", action="store_true")
    parser.add_argument("--frame-columns", action="store_true")
    parser.add_argument("--native-video", type=Path)
    parser.add_argument("--human-video-repeat", type=int, default=1)
    parser.add_argument("--learned-thoughts", action="store_true")
    parser.add_argument("--speech-train-per-command", type=int, default=360)
    parser.add_argument("--speech-validation-per-command", type=int, default=24)
    args = parser.parse_args()
    if min(args.steps, args.train_scenes, args.validation_scenes, args.batch, args.eval_every, args.human_video_repeat) < 1:
        parser.error("positive training and validation dimensions required")
    if any(not 1 <= at <= args.steps for at in args.snapshots):
        parser.error("snapshot steps must lie within training")
    if args.lr <= 0 or args.action_weight <= 0 or min(args.text_replay_weight, args.copy_weight) < 0:
        parser.error("invalid loss or optimizer settings")
    if (args.triple_train or args.triple_validation or args.spoken_view_train or args.spoken_view_validation) and not args.spoken_interruptions:
        parser.error("triple streams require spoken interruption training")
    if args.split_stop and not (args.spoken_interruptions and args.sensory_policy):
        parser.error("separate stop training requires sensory policy and spoken interruptions")
    if args.spoken_interruptions and args.speech is None:
        parser.error("spoken interruption training requires the speech archive")
    if args.jitter_playback is not None and not args.jitter_output:
        parser.error("microphone playback augmentation requires --jitter-output")
    if args.copy_weight and not args.copy:
        parser.error("copy alignment loss requires the native copy head")
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed + 1)
    model, source = load_checkpoint(args.base, args.tokenizer)
    if args.visual_transition or args.native_video is not None or args.response_context or args.frame_columns:
        config = replace(model.config, visual_transition=args.visual_transition,
                         temporal_video=args.native_video is not None, response_context=args.response_context,
                         frame_columns=args.frame_columns)
        extended = DuplexLM(config)
        unloaded = extended.load_state_dict(model.state_dict(), strict=False)
        added = ("visual_transition.", "temporal_video.", "temporal_projection.", "response_context.",
                 "frame_positions")
        if unloaded.unexpected_keys or any(not name.startswith(added) for name in unloaded.missing_keys):
            raise ValueError("native vision checkpoint has incompatible base tensors")
        model = extended
        if args.native_video is not None:
            visual = torch.load(args.native_video, map_location="cpu", weights_only=True)
            if visual["format"] != VIDEO_FORMAT or visual["labels"] != VIDEO_CLASSES:
                raise ValueError("native video checkpoint uses a different action inventory")
            model.temporal_video.load_state_dict(visual["model"])
            model.temporal_video.requires_grad_(False)
    if args.native_acoustic is not None:
        acoustic = torch.load(args.native_acoustic, map_location="cpu", weights_only=True)
        if acoustic["format"] != ACOUSTIC_FORMAT or acoustic["classes"] != ACOUSTIC_CLASSES:
            raise ValueError("native acoustic checkpoint uses a different command inventory")
        model.config = replace(model.config, acoustic_context=True)
        model.near_field = DuplexAcousticEncoder(classes=len(ACOUSTIC_CLASSES))
        model.near_field.load_state_dict(acoustic["weights"])
        model.near_field.requires_grad_(False)
        model.voice_projection = torch.nn.Linear(128 + len(ACOUSTIC_CLASSES), model.config.width, bias=False)
    if args.sensory_policy:
        model.config = replace(model.config, sensory_policy=True)
    if args.learned_thoughts:
        model.config = replace(model.config, learned_thoughts=True)
    if args.spoken_interruptions:
        model.config = replace(model.config, action_count=4, split_stop=args.split_stop)
        if args.split_stop:
            model.stop_head = torch.nn.Linear(model.config.width, 1)
        else:
            projection = torch.nn.Linear(model.config.width, 4, bias=False)
            with torch.no_grad():
                projection.weight[:3].copy_(model.action_head.weight)
            model.action_head = projection
    if args.copy:
        model.config = replace(model.config, copy_window=model.config.window)
        model.copy = CopyHead(model.config.width)
    if source["stage"] != "text":
        raise ValueError("expected a native text pretraining checkpoint")
    if args.corpus is not None:
        corpus = TextBatches(args.corpus)
        if corpus.digest != source["settings"]["text_manifest_sha256"]:
            raise ValueError("text replay corpus differs from the pretraining corpus")
    else:
        corpus = None
    tokenizer = DuplexTokenizer.load(args.tokenizer)
    train = [scene("train", index, diversified=args.diversified) for index in range(args.train_scenes)]
    validation = [scene("validation", index, diversified=args.diversified) for index in range(args.validation_scenes)]
    train.extend(motion_scene("train", index) for index in range(args.motion_train))
    validation.extend(motion_scene("validation", index) for index in range(args.motion_validation))
    train.extend(watch_scene("train", index) for index in range(args.watch_train))
    validation.extend(watch_scene("validation", index) for index in range(args.watch_validation))
    if args.speech is not None:
        if file_sha256(args.speech) != DATASET_SHA256:
            raise ValueError("speech command archive checksum mismatch")
        train.extend(speech_scenes(args.speech, "train", args.speech_train_per_command,
                                   interruption=args.spoken_interruptions))
        validation.extend(speech_scenes(args.speech, "validation", args.speech_validation_per_command,
                                        interruption=args.spoken_interruptions))
    if args.triple_train:
        train.extend(triple_scenes(args.speech, "train", args.triple_train, varied_briefs=args.varied_briefs))
    if args.triple_validation:
        validation.extend(triple_scenes(args.speech, "validation", args.triple_validation))
    if args.spoken_view_train:
        train.extend(spoken_view_scenes(args.speech, "train", args.spoken_view_train, paired=args.paired_spoken_view))
    if args.spoken_view_validation:
        validation.extend(spoken_view_scenes(args.speech, "validation", args.spoken_view_validation, paired=args.paired_spoken_view))
    if args.human_video is not None:
        train.extend(human_video_scenes(args.human_video, "train") * args.human_video_repeat)
        validation.extend(human_video_scenes(args.human_video, "validation", limit=28))
    if args.jitter_output:
        timed = [jitter_scene(item) for item in train if item.kind.startswith(("triple_", "watch_", "correction", "unrelated", "spoken_view_"))]
        if args.jitter_playback is not None:
            playback = load_playback(args.jitter_playback)
            gains = (-18, -12, -6, 0)
            timed = [mix_playback(item, playback, gains[index % len(gains)]) for index, item in enumerate(timed)]
        train.extend(timed)
    def encode_all(scenes, *, sensory_only=False):
        return [encode_scene(item, tokenizer, learned_thoughts=args.learned_thoughts,
                             sensory_only=sensory_only, acoustic_context=model.config.acoustic_context,
                             visual_transition=model.config.visual_transition, temporal_video=model.config.temporal_video,
                             frame_columns=model.config.frame_columns)
                for item in scenes]

    train_examples = encode_all(train)
    validation_examples = encode_all(validation)
    train_routes = encode_all(train, sensory_only=True) if args.sensory_policy else None
    val_routes = encode_all(validation, sensory_only=True) if args.sensory_policy else None
    if max(len(example.tokens) for example in train_examples + validation_examples) > model.config.window:
        raise ValueError("interleaved scene exceeds the native context window")

    args.output.mkdir(parents=True)
    model.to(args.device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=args.device == "cuda")
    scaler = torch.amp.GradScaler(args.device, enabled=args.device == "cuda")
    settings = {
        "base_sha256": file_sha256(args.base), "base_progress": source["progress"]["step"],
        "train_scenes": len(train), "validation_scenes": len(validation),
        "copy": args.copy, "copy_weight": args.copy_weight, "diversified": args.diversified,
        "human_video_sha256": file_sha256(args.human_video / "manifest.json") if args.human_video else None,
        "motion_train": args.motion_train, "motion_validation": args.motion_validation,
        "watch_train": args.watch_train, "watch_validation": args.watch_validation,
        "visual_transition": args.visual_transition, "response_context": args.response_context,
        "frame_columns": args.frame_columns,
        "human_video_repeat": args.human_video_repeat,
        "native_video_sha256": file_sha256(args.native_video) if args.native_video else None,
        "jitter_playback_sha256": file_sha256(args.jitter_playback) if args.jitter_playback else None,
        "native_acoustic_sha256": file_sha256(args.native_acoustic) if args.native_acoustic else None,
        "sensory_policy": args.sensory_policy, "split_stop": args.split_stop, "jitter_output": args.jitter_output, "varied_briefs": args.varied_briefs, "triple_train": args.triple_train, "triple_validation": args.triple_validation,
        "spoken_interruptions": args.spoken_interruptions, "learned_thoughts": args.learned_thoughts,
        "speech_source_sha256": DATASET_SHA256 if args.speech is not None else None,
        "speech_train_per_command": args.speech_train_per_command if args.speech is not None else 0,
        "speech_validation_per_command": args.speech_validation_per_command if args.speech is not None else 0,
        "train_scenes_sha256": scene_digest(train), "validation_scenes_sha256": scene_digest(validation),
        "batch": args.batch, "steps": args.steps, "seed": args.seed, "lr": args.lr,
        "action_weight": args.action_weight, "text_replay_weight": args.text_replay_weight if corpus else 0.0,
        "provenance": capture(SOURCES),
    }
    del source
    write_json(args.output / "run.json", settings)
    args.output.joinpath("tokenizer.json").write_bytes(args.tokenizer.read_bytes())
    start = perf_counter()
    best = None
    losses = []
    latest = args.output / "checkpoint.pt"

    with (args.output / "metrics.jsonl").open("x", encoding="utf-8", buffering=1) as records:
        for step in range(1, args.steps + 1):
            indices = torch.randint(len(train_examples), (args.batch,), generator=generator)
            examples = [train_examples[i] for i in indices.tolist()]
            optimizer.zero_grad(set_to_none=True)
            total, report = objective(model, examples, args.device, action_weight=args.action_weight,
                                      copy_weight=args.copy_weight,
                                      route_examples=[train_routes[i] for i in indices.tolist()] if train_routes else None)
            if corpus is not None and step % 4 == 0:
                raw = torch.cat([corpus.draws(lang, "train", length=model.config.window, count=2, generator=generator)
                                 for lang in ("en", "zh")])
                total = total + args.text_replay_weight * loss(model, raw, args.device, mixed=args.device == "cuda")
            if not torch.isfinite(total):
                raise FloatingPointError("nonfinite native interaction loss")
            scaler.scale(total).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            losses.append(report)
            if step == 1 or step % args.eval_every == 0 or step == args.steps or step in args.snapshots:
                model.eval()
                with torch.inference_mode():
                    checked = [objective(model, validation_examples[i:i + args.batch], args.device,
                                         action_weight=args.action_weight,
                                         route_examples=val_routes[i:i + args.batch] if val_routes else None)[1]
                               for i in range(0, len(validation_examples), args.batch)]
                model.train()

                def summary(rows):
                    return {
                        "word_loss": sum(row[0] for row in rows) / len(rows),
                        "action_loss": sum(row[1] for row in rows) / len(rows),
                        "action_correct": sum(row[2] for row in rows),
                        "action_total": sum(row[3] for row in rows),
                    }

                progress = {"step": step, "training_seconds": perf_counter() - start, "train": summary(losses),
                            "validation": summary(checked)}
                loss_value = progress["validation"]["word_loss"] + args.action_weight * progress["validation"]["action_loss"]
                improves = best is None or loss_value < best
                if improves or step in args.snapshots:
                    checkpoint = latest if improves else args.output / f"interaction-step-{step}.pt"
                    save_checkpoint(checkpoint, model, tokenizer_sha256=file_sha256(args.tokenizer), stage="interaction",
                                    progress=progress, optimizer=optimizer, rng=generator, settings=settings)
                    if improves:
                        best = loss_value
                        if step in args.snapshots:
                            (args.output / f"interaction-step-{step}.pt").hardlink_to(latest)
                records.write(json.dumps(progress, allow_nan=False) + "\n")
                write_json(args.output / "status.json", {**progress, "phase": "running"})
                print(json.dumps(progress, allow_nan=False), flush=True)
                losses.clear()
    write_json(args.output / "status.json", {
        **progress, "phase": "finished", "checkpoint_sha256": file_sha256(latest),
        "peak_cuda_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else None,
    })


if __name__ == "__main__":
    main()
