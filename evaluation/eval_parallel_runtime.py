"""Check the streaming runtime, real artifacts, and reversible fuzzy recall."""

import argparse
from collections import Counter
from pathlib import Path
import struct
from time import perf_counter
import wave

import torch
from torch.nn import functional as F

from evaluation.parallel_stream_audio import CosineBasis
from evaluation.parallel_stream_fixtures import episodes, vocabulary
from evaluation.provenance import capture
from models.duplex_lm import file_sha256, load_checkpoint
from runtime.duplex_tokens import DuplexTokenizer
from runtime.parallel_stream import InputPorts, StreamRuntime
from training.train_duplex_text import write_json


SOURCES = (
    "models/parallel_stream.py", "runtime/parallel_stream.py", "evaluation/parallel_stream_audio.py",
    "evaluation/parallel_stream_fixtures.py", "evaluation/eval_parallel_runtime.py",
)


def state_size(state):
    tensors = (*state.layers, state.perception, state.reasoning, state.delivered)
    return sum(item.nbytes for item in tensors) + (state.microphone.nbytes if state.microphone is not None else 0)


def port_inputs(batch, tick, index):
    flags = batch.present[tick, index].tolist()
    outputs = [one[tick, index:index + 1] if present else None for one, present in zip(
        (batch.text, batch.background, batch.vision, batch.voice), flags, strict=True,
    )]
    return InputPorts(*outputs, elapsed=float(batch.elapsed[tick, index, 0]))


def decode_text(tokenizer, tensor):
    return tokenizer.decode(tensor.tolist()) if tensor is not None else None


@torch.inference_mode()
def replay(model, tokenizer, batch, directory, deliberation):
    counts = Counter()
    samples = []
    audio = CosineBasis(bins=model.config.audio_bins)
    example_audio = []
    example_images = []
    row_latency = []
    for index in range(batch.text.size(1)):
        runtime = StreamRuntime(model)
        length = state_size(runtime.state)
        rows = []
        for tick in range(batch.text.size(0)):
            ports = port_inputs(batch, tick, index)
            previous = runtime.propose() if tick == 4 else None
            start = perf_counter()
            runtime.receive(ports)
            if previous is not None:
                counts["rejected_stale_proposals"] += not runtime.commit(previous)
            proposal = runtime.propose(deliberation=deliberation)
            accepted = runtime.commit(proposal)
            if not accepted:
                raise RuntimeError("current causal proposal was rejected")
            row_latency.append(perf_counter() - start)
            outputs = proposal.output
            role = int(batch.action[tick, index])
            target = batch.output_present[tick, index].tolist()
            observed = outputs.text is not None or outputs.audio is not None or outputs.vision is not None
            counts["ticks"] += 1
            counts["correct_actions"] += proposal.action == role
            counts["deliberation_steps"] += proposal.thought
            counts["deliberation_while_emitting"] += proposal.thought and observed
            counts["perception_while_emitting"] += bool(batch.present[tick, index].any()) and observed
            counts["simultaneous_sensor_inputs_while_emitting"] += sum(x is not None for x in (ports.text, ports.audio, ports.vision, ports.voice)) >= 3 and observed
            counts["no_output_when_expected_silent"] += not observed and not any(target)
            counts["false_emissions"] += observed and not any(target)
            counts["expected_emissions"] += any(target)
            counts["actual_emissions"] += observed
            if target[0]:
                counts["correct_text"] += outputs.text is not None and int(outputs.text[0]) == int(batch.output_text[tick, index])
            if target[1]:
                counts["correct_audio_tone"] += (
                    outputs.audio is not None and int(outputs.audio.argmax()) == int(batch.output_audio[tick, index].argmax())
                )
            if target[2]:
                counts["vision_emissions"] += outputs.vision is not None
            if role == 4:
                counts["target_stops"] += 1
                counts["correct_stops"] += proposal.action == role and not observed
            counts["fixed_state_size_steps"] += state_size(runtime.state) == length
            if directory is not None and index < 6:
                rows.append({
                    "tick": tick, "action": proposal.action, "expected_action": role,
                    "think": proposal.thought, "text": decode_text(tokenizer, outputs.text),
                    "audio_bin": int(outputs.audio.argmax()) if outputs.audio is not None else None,
                })
                if outputs.audio is not None:
                    example_audio.append(audio.decode(outputs.audio[0].cpu()).clamp(-1, 1))
                if outputs.vision is not None:
                    example_images.append(outputs.vision[0].cpu())
        if rows:
            samples.append(rows)
    if directory is not None:
        if example_audio:
            joined = torch.cat(example_audio)
            pcm = joined.mul(32767).round().to(torch.int16)
            with wave.open(str(directory / "native-output.wav"), "wb") as handle:
                handle.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                handle.writeframes(struct.pack("<" + "h" * len(pcm), *pcm.tolist()))
        if example_images:
            panel = torch.cat(example_images, dim=-1)
            rgb = panel.permute(1, 2, 0).mul(255).round().to(torch.uint8).numpy().tobytes()
            header = f"P6\n{panel.size(2)} {panel.size(1)}\n255\n".encode()
            (directory / "native-output.ppm").write_bytes(header + rgb)
        write_json(directory / "example-text-and-actions.json", samples)
    row_latency = sorted(row_latency)
    return {"counts": dict(counts), "one_stream_state_bytes": length,
            "median_seconds_per_tick": row_latency[len(row_latency) // 2],
            "p95_seconds_per_tick": row_latency[int((len(row_latency) - 1) * .95)]}


@torch.inference_mode()
def memory_trials(model, symbols, device, trials=128, *, seed=18583):
    entities = [symbols[name] for name in ("garden", "desert", "forest", "mountain", "river", "island", "bridge", "cloud")]
    values = [symbols[name] for name in ("copper", "silver", "gold", "stone")]
    rng = torch.Generator().manual_seed(seed)

    def enter(runtime, entity, query):
        runtime.reset_context()
        for token in (symbols[query], entity):
            runtime.receive(InputPorts(text=torch.tensor([token], device=device)))

    def answer(runtime, entity, marker, *, memory=True):
        enter(runtime, entity, marker)
        weights = runtime.memory.weights if memory else None
        features = runtime.model.project(runtime.state, weights)
        logits = runtime.model.read_ports(features)["text"]
        return int(logits.argmax(dim=-1)[0]), runtime.model.query(runtime.state)[0]

    counts = Counter()
    aliases = []
    for trial in range(trials):
        runtime = StreamRuntime(model, memory_capacity=8)
        addresses = [entities[index] for index in torch.randperm(len(entities), generator=rng)[:4]]
        assignments = [values[index] for index in torch.randint(len(values), (3,), generator=rng)]
        for index, (entity, label) in enumerate(zip(addresses[:3], assignments, strict=True)):
            enter(runtime, entity, "map")
            runtime.learn(f"{trial}-{index}", torch.tensor([label], device=device))
        baseline = runtime.memory.weights
        for entity, label in zip(addresses[:3], assignments, strict=True):
            exact, key = answer(runtime, entity, "map")
            fuzzy, paraphrase = answer(runtime, entity, "key")
            ablated, _ = answer(runtime, entity, "key", memory=False)
            aliases.append(float(F.cosine_similarity(key, paraphrase, dim=0)))
            counts["known_queries"] += 1
            counts["correct_exact"] += exact == label
            counts["correct_fuzzy"] += fuzzy == label
            counts["correct_without_memory"] += ablated == label
        unknown, _ = answer(runtime, addresses[-1], "key")
        counts["unknown_queries"] += 1
        counts["unknown_abstentions"] += unknown == symbols["unknown"]
        replacement = values[(values.index(assignments[0]) + 1) % len(values)]
        enter(runtime, addresses[0], "map")
        runtime.learn(f"{trial}-replacement", torch.tensor([replacement], device=device))
        corrected, _ = answer(runtime, addresses[0], "key")
        counts["corrected_recall"] += corrected == replacement
        runtime.revoke(f"{trial}-replacement")
        counts["exact_weight_restorations"] += torch.equal(runtime.memory.weights, baseline)
        restored, _ = answer(runtime, addresses[0], "key")
        counts["restored_recall"] += restored == assignments[0]
        counts["correction_and_undo_trials"] += 1
    return {"counts": dict(counts), "mean_same_entity_cosine": sum(aliases) / len(aliases)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--episodes", type=int, default=160)
    parser.add_argument("--memory-trials", type=int, default=128)
    parser.add_argument("--episode-seed", type=int, default=5219)
    parser.add_argument("--memory-seed", type=int, default=18583)
    args = parser.parse_args()
    if min(args.episodes, args.memory_trials) < 1:
        parser.error("episode and memory trial counts must be positive")
    model, meta = load_checkpoint(args.checkpoint, args.tokenizer)
    if meta["stage"] != "parallel-interaction":
        raise ValueError("expected a native parallel interaction checkpoint")
    model.to(args.device).eval()
    tokenizer = DuplexTokenizer.load(args.tokenizer)
    symbols = vocabulary(tokenizer)
    generator = torch.Generator().manual_seed(args.episode_seed)
    batch = episodes(model.config, symbols, args.episodes, generator, held_out=True).to(args.device)
    args.output.mkdir(parents=True)
    result = {
        "format": "pbslm.parallel_stream.runtime.v1", "checkpoint_sha256": file_sha256(args.checkpoint),
        "symbolic_controller": replay(model, tokenizer, batch, args.output, True),
        "controller_without_thought": replay(model, tokenizer, batch, None, False),
        "memory": memory_trials(model, symbols, args.device, args.memory_trials, seed=args.memory_seed),
        "episode_seed": args.episode_seed, "memory_seed": args.memory_seed,
        "device": args.device, "provenance": capture(SOURCES),
    }
    write_json(args.output / "report.json", result)
    print(result["symbolic_controller"], result["memory"])


if __name__ == "__main__":
    main()
