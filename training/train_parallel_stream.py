"""Train the native multimodal controller from scratch or from its text-only run."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from evaluation.parallel_stream_fixtures import episodes, vocabulary
from evaluation.provenance import capture
from models.duplex_lm import file_sha256, load_checkpoint, save_checkpoint
from models.parallel_stream import StreamConfig, StreamModel
from runtime.duplex_tokens import DuplexTokenizer
from runtime.parallel_stream import delta_write
from training.train_duplex_text import write_json


SOURCES = (
    "models/parallel_stream.py", "training/train_parallel_stream.py",
    "runtime/parallel_stream.py", "evaluation/parallel_stream_fixtures.py",
)


def scores(model, batch, *, inference=False, deliberation=True, close_port=None, feedback=None):
    state = model.start(batch.text.size(1))
    outputs = []
    thought_logits = []
    for index, ports in enumerate(batch.present):
        if close_port is not None:
            ports = ports.clone()
            ports[:, close_port] = False
        inputs = dict(text=batch.text[index], audio=batch.background[index], vision=batch.vision[index],
                      voice=batch.voice[index], present=ports, elapsed=batch.elapsed[index])
        looked = model.ingest(state, **inputs)
        if model.config.idle_dynamics:
            state = looked
        else:
            visible = ports.any(dim=1, keepdim=True)
            state = replace(state,
                            layers=tuple(torch.where(visible, new, old)
                                         for new, old in zip(looked.layers, state.layers, strict=True)),
                            perception=torch.where(visible, looked.perception, state.perception),
                            microphone=(torch.where(visible[:, None], looked.microphone, state.microphone)
                                        if looked.microphone is not None else None))
        initial = model.project(state)
        thought = model.do_think(initial).squeeze(-1)
        thought_logits.append(thought)
        if deliberation:
            moved = model.deliberate(state)
            chosen = thought >= 0 if inference else batch.think[index]
            if feedback is not None:
                chosen = torch.where(feedback, thought >= 0, chosen)
            state = replace(state, reasoning=torch.where(chosen[:, None], moved.reasoning, state.reasoning))
        values = model.read_state(state)
        outputs.append(values)
        present = batch.output_present[index]
        text, audio, vision = batch.output_text[index], batch.output_audio[index], batch.output_vision[index]
        if inference or feedback is not None:
            device = values["action"].device
            willing = torch.isin(values["action"].argmax(-1), torch.tensor([1, 2, 3], device=device))
            emitted = (values["emit"] >= 0) & willing[:, None]
            predicted_text = values["text"].argmax(-1)
            predicted_audio = values["audio"].detach()
            predicted_vision = values["vision"].reshape_as(vision).detach()
            if inference:
                present, text, audio, vision = emitted, predicted_text, predicted_audio, predicted_vision
            else:
                present = torch.where(feedback[:, None], emitted, present)
                text = torch.where(feedback, predicted_text, text)
                audio = torch.where(feedback[:, None], predicted_audio, audio)
                vision = torch.where(feedback[:, None, None, None], predicted_vision, vision)
        state = model.commit_output(state, text=text, audio=audio, vision=vision, present=present)
    fields = {name: torch.stack([one[name] for one in outputs]) for name in outputs[0] if name != "think"}
    fields["think"] = torch.stack(thought_logits)
    return fields


def memory_episode(model, words, generator, batch, device):
    """Write several independent facts and answer seen and unseen entity questions."""
    names = torch.tensor([words[name] for name in ("garden", "desert", "forest", "mountain", "river", "island",
                                                  "bridge", "cloud")])
    values = torch.tensor([words[name] for name in ("copper", "silver", "gold", "stone")])
    associations = 3
    per_session = associations + 1
    order = torch.rand((batch, len(names)), generator=generator).argsort(dim=-1)[:, :per_session]
    entities = names[order].flatten().to(device)
    labels = values[torch.randint(len(values), (batch, associations), generator=generator)].to(device)
    abstain = labels.new_full((batch, 1), words["unknown"])
    expectations = torch.cat((labels, abstain), dim=-1)
    markers = torch.full((len(entities),), words["map"], device=device)
    paraphrase = torch.full((len(entities),), words["key"], device=device)
    learned = model.ingest(model.start(len(entities)), text=markers)
    learned = model.ingest(learned, text=entities)
    queried = model.ingest(model.start(len(entities)), text=paraphrase)
    queried = model.ingest(queried, text=entities)
    width = model.config.memory_width
    keys = model.query(learned).reshape(batch, per_session, width)
    queries = model.query(queried).reshape(batch, per_session, width)
    value = model.memory_value(model.tokens(labels)).float().tanh()
    weights = value.new_zeros((batch, width, width))
    for index in range(associations):
        weights = delta_write(weights, keys[:, index], value[:, index], 1.)
    memories = weights.repeat_interleave(per_session, dim=0)
    logits = model.read_ports(model.project(queried, memories))["text"]
    alignment = keys @ queries.transpose(-1, -2)
    target = torch.eye(per_session, device=device)
    separation = F.mse_loss(alignment, target.expand_as(alignment))
    return F.cross_entropy(logits, expectations.flatten()) + .8 * separation


def objective(model, batch, words, rng, device, *, feedback_fraction=0., feedback_rng=None):
    feedback = (torch.rand(batch.text.size(1), generator=feedback_rng).to(device) < feedback_fraction
                if feedback_fraction else None)
    prediction = scores(model, batch, feedback=feedback)
    speaks = batch.output_present[..., 0]
    action = F.cross_entropy(prediction["action"].flatten(0, 1), batch.action.flatten())
    spoken = speaks.sum().clamp_min(1)
    text = F.cross_entropy(prediction["text"][speaks], batch.output_text[speaks], reduction="sum") / spoken
    audio = (prediction["audio"] - batch.output_audio).square().mean(-1)[speaks].sum() / spoken
    vision = (prediction["vision"] - batch.output_vision.flatten(2)).square().mean(-1)[speaks].sum() / spoken
    emit = F.binary_cross_entropy_with_logits(prediction["emit"], batch.output_present.float())
    thought = F.binary_cross_entropy_with_logits(prediction["think"], batch.think.float())
    memory = memory_episode(model, words, rng, len(batch.text[0]), device)
    return action + text + 6 * audio + 3 * vision + .6 * emit + .35 * thought + .7 * memory


@torch.inference_mode()
def evaluate(model, batch, **options):
    p = scores(model, batch, inference=True, **options)
    actions = p["action"].argmax(-1)
    emitted = p["emit"] >= 0
    emitted = emitted & torch.isin(actions, torch.tensor([1, 2, 3], device=actions.device))[..., None]
    text = (p["text"].argmax(-1) == batch.output_text) & emitted[..., 0]
    audio = (p["audio"].argmax(-1) == batch.output_audio.argmax(-1)) & emitted[..., 1]
    vision = (p["vision"] - batch.output_vision.flatten(2)).square().mean(dim=-1)
    target = batch.output_present[..., 0]
    stop = batch.action == 4
    return {
        "actions": int((actions == batch.action).sum()), "action_opportunities": actions.numel(),
        "thoughts": int(((p["think"] >= 0) == batch.think).sum()),
        "thoughts_and_emitting": int(((p["think"] >= 0) & emitted.any(dim=-1)).sum()),
        "false_emissions": int((emitted.any(dim=-1) & ~target).sum()),
        "stops": int(((actions == 4) & stop).sum()), "stop_opportunities": int(stop.sum()),
        "text": int((text & target).sum()), "audio": int((audio & target).sum()),
        "vision_squared_error": float(vision[target].sum() / target.sum().clamp_min(1)),
        "output_opportunities": int(target.sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=277)
    parser.add_argument("--report-every", type=int, default=250)
    parser.add_argument("--feedback-fraction", type=float, default=0.)
    parser.add_argument("--idle-dynamics", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.feedback_fraction <= 1:
        parser.error("feedback fraction must be in [0, 1]")
    if min(args.batch, args.steps, args.report_every) < 1:
        parser.error("batch, steps and reporting interval must be positive")

    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed + 1)
    feedback_rng = torch.Generator().manual_seed(args.seed + 2)
    tok = DuplexTokenizer.load(args.tokenizer)
    words = vocabulary(tok)
    if args.base is None:
        model = StreamModel(StreamConfig(tok.vocab_size, width=args.width, depth=args.depth, port_version=2,
                                         idle_dynamics=args.idle_dynamics))
    else:
        source, _ = load_checkpoint(args.base, args.tokenizer)
        if not isinstance(source, StreamModel) or source.config.port_version != 1:
            raise ValueError("expected a parallel text-only checkpoint")
        model = StreamModel(replace(source.config, port_version=2, idle_dynamics=args.idle_dynamics))
        previous = source.state_dict()
        gains = model.port_gain.detach().clone()
        gains[:3] = previous["port_gain"]
        previous["port_gain"] = gains
        missing, unexpected = model.load_state_dict(previous, strict=False)
        expected = {"voice.weight", "emit.weight", "emit.bias", "memory_value.weight"}
        if set(missing) != expected or unexpected:
            raise ValueError("text checkpoint has incompatible parameters")
    model.to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, fused=args.device == "cuda")
    args.output.mkdir(parents=True)
    token_hash = file_sha256(args.tokenizer)
    train_meta = {
        "seed": args.seed, "batch": args.batch, "device": args.device,
        "feedback_fraction": args.feedback_fraction,
        "idle_dynamics": args.idle_dynamics,
        "initialization": file_sha256(args.base) if args.base is not None else "random",
        "provenance": capture(SOURCES),
    }
    (args.output / "tokenizer.json").write_bytes(args.tokenizer.read_bytes())
    validation = episodes(model.config, words, 64, torch.Generator().manual_seed(2389)).to(args.device)
    start = perf_counter()
    with (args.output / "steps.jsonl").open("x", buffering=1) as trace:
        for step in range(1, args.steps + 1):
            batch = episodes(model.config, words, args.batch, rng).to(args.device)
            optimizer.zero_grad(set_to_none=True)
            fraction = args.feedback_fraction * min(1., step / 350.)
            loss = objective(model, batch, words, rng, args.device, feedback_fraction=fraction,
                             feedback_rng=feedback_rng)
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite stream objective")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            if step == 1 or step % args.report_every == 0 or step == args.steps:
                summary = {"step": step, "elapsed_seconds": perf_counter() - start,
                           "loss": float(loss.detach()), "validation": evaluate(model, validation)}
                trace.write(json.dumps(summary, allow_nan=False) + "\n")
                write_json(args.output / "status.json", {"phase": "running", **summary})
                print(json.dumps(summary, allow_nan=False), flush=True)
                save_checkpoint(args.output / "checkpoint.pt", model, tokenizer_sha256=token_hash,
                                stage="parallel-interaction", progress=summary, optimizer=optimizer, rng=rng,
                                settings=train_meta)
    test = episodes(model.config, words, 192, torch.Generator().manual_seed(4473), held_out=True).to(args.device)
    summary = {"phase": "finished", **summary, "settings": train_meta, "test": {
        "full": evaluate(model, test),
        "without_thought": evaluate(model, test, deliberation=False),
        **{f"without_{name}": evaluate(model, test, close_port=index)
           for index, name in enumerate(("text", "background", "vision", "voice"))},
    }, "checkpoint_sha256": file_sha256(args.output / "checkpoint.pt")}
    write_json(args.output / "status.json", summary)


if __name__ == "__main__":
    main()
