"""Compare full fine-tuning with frozen-backbone, new-weight-only learning."""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
from functools import partial
import json
import math
from pathlib import Path
import random
from time import monotonic

import torch
from torch.nn import functional as F

from evaluation.duplex_growth_data import evaluation_examples, training_examples
from evaluation.duplex_weight_research import encode_examples, evaluate, fact_batch, predict, select_batch, train_step
from evaluation.provenance import capture
from models.duplex_growth import widen_feed_forward
from models.duplex_lm import file_sha256, load_checkpoint
from runtime.duplex_tokens import DuplexTokenizer
from training.train_duplex_text import TextBatches, write_json


def freeze_backbone_train_new_slices(model, extra):
    old_width = model.config.ffn_width or 4 * model.config.width
    widen_feed_forward(model, extra)
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    hooks = []
    for block in model.blocks:
        block.up.weight.requires_grad_(True)
        block.down.weight.requires_grad_(True)

        def mask_old_rows(gradient, boundary=old_width):
            gradient = gradient.clone()
            gradient[:boundary] = 0
            return gradient

        def mask_old_columns(gradient, boundary=old_width):
            gradient = gradient.clone()
            gradient[:, :boundary] = 0
            return gradient

        hooks.append(block.up.weight.register_hook(mask_old_rows))
        hooks.append(block.down.weight.register_hook(mask_old_columns))
    return hooks, old_width


def old_weight_differences(model, original_state, old_width):
    differences = []
    for name, parameter in model.named_parameters():
        original = original_state[name]
        current = parameter.detach().cpu()
        if name.endswith(".up.weight"):
            current = current[:old_width]
            original = original[:old_width]
        elif name.endswith(".down.weight"):
            current = current[:, :old_width]
            original = original[:, :old_width]
        if not torch.equal(current, original):
            differences.append(name)
    return differences


def growth_delta(model, old_width, initial_up, initial_down):
    squared = 0.0
    for index, block in enumerate(model.blocks):
        up_delta = (block.up.weight.detach()[-(block.up.out_features - old_width):]
                    - initial_up[index].to(block.up.weight.device))
        down_delta = (block.down.weight.detach()[:, old_width:]
                      - initial_down[index].to(block.down.weight.device))
        squared += up_delta.float().square().sum().item()
        squared += down_delta.float().square().sum().item()
    return squared**0.5


def answer_logits(model, rows, device):
    ids, labels = fact_batch(rows, device)
    hidden, _ = model.encode(ids)
    return model.logits(hidden[labels != -100]).float()


@torch.inference_mode()
def make_anchors(model, tokenizer, facts, device):
    candidates = []
    for row in facts["stations"]:
        if row["batch"] != 0:
            continue
        station, city = row["station"], row["city"]
        for template in ("For someone going to {} Station, the destination city is",
                         "{} Station is in the city of"):
            candidates.append((template.format(station), city))
    model.eval()
    guesses = predict(model, tokenizer, [prompt for prompt, _ in candidates], device)
    rows = [(prompt, f" {city}.") for (prompt, city), guess in zip(candidates, guesses, strict=True)
            if guess.split(".", 1)[0].strip().casefold() == city.casefold()]
    encoded = encode_examples(tokenizer, rows, model.config.window)
    anchors = [(row, answer_logits(model, [row], device).log_softmax(dim=-1).cpu()) for row in encoded]
    model.train()
    return rows, anchors


def anchor_kl(model, rows, targets, *, device, weight):
    logits = answer_logits(model, rows, device)
    return weight * F.kl_div(logits.log_softmax(dim=-1), targets, reduction="batchmean", log_target=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "facts", "corpus", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--interval", type=int, default=500)
    parser.add_argument("--extra", type=int, default=256)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=671094)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--anchor-weight", type=float, default=0.0)
    args = parser.parse_args()
    if min(args.steps, args.interval, args.extra, args.batch) < 1 or args.batch % 2:
        parser.error("steps, interval, width increment and even batch size must be positive")
    if not math.isfinite(args.anchor_weight) or args.anchor_weight < 0:
        parser.error("anchor weight must be finite and nonnegative")

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    facts = json.loads(args.facts.read_text(encoding="utf-8"))
    corpus = TextBatches(args.corpus)
    tokenizer = DuplexTokenizer.load(corpus.tokenizer_path)
    base, checkpoint = load_checkpoint(args.base, corpus.tokenizer_path)
    original_state = {name: value.detach().cpu().clone() for name, value in base.named_parameters()}
    del checkpoint

    cases = evaluation_examples(facts, 1)
    new, old = training_examples(facts, 1)
    new = encode_examples(tokenizer, new, base.config.window)
    old = encode_examples(tokenizer, old, base.config.window)
    fixed = base
    grown = deepcopy(base)
    hooks, old_width = freeze_backbone_train_new_slices(grown, args.extra)
    initial_up = [block.up.weight.detach()[-args.extra:].clone() for block in grown.blocks]
    initial_down = [block.down.weight.detach()[:, -args.extra:].clone() for block in grown.blocks]
    models = {"full_finetune": fixed, "new_weights_only": grown}
    device = torch.device(args.device)
    for model in models.values():
        model.to(device)
    anchor_prompts, anchors = [], []
    if args.anchor_weight:
        anchor_prompts, anchors = make_anchors(fixed, tokenizer, facts, device)
        if not anchors:
            raise RuntimeError("no truth-matching teacher targets formed the retention anchors")

    optimizers = {
        "full_finetune": torch.optim.AdamW(fixed.parameters(), lr=9e-5, weight_decay=0.0,
                                            fused=device.type == "cuda"),
        "new_weights_only": torch.optim.AdamW(
            [parameter for parameter in grown.parameters() if parameter.requires_grad],
            lr=9e-5, weight_decay=0.0, fused=device.type == "cuda",
        ),
    }
    scalers = {name: torch.amp.GradScaler(device.type, enabled=device.type == "cuda") for name in models}
    initial_metrics = {name: evaluate(model, tokenizer, corpus, cases, device, full=True)
                       for name, model in models.items()}
    started_utc = datetime.now(timezone.utc).isoformat()
    start = monotonic()
    history = []
    recent = {}
    initial_parameters = sum(parameter.numel() for parameter in fixed.parameters())
    added_parameters = sum(2 * fixed.config.width * args.extra for _ in fixed.blocks)
    source = capture(("evaluation/duplex_growth_isolation.py", "evaluation/duplex_growth_data.py",
                      "evaluation/duplex_weight_research.py", "models/duplex_growth.py"))
    manifest = {
        "base_sha256": file_sha256(args.base), "facts_sha256": file_sha256(args.facts),
        "corpus_manifest_sha256": corpus.digest, "seed": args.seed, "steps": args.steps,
        "batch": args.batch, "extra_per_layer": args.extra, "initial_width": old_width,
        "initial_parameters": initial_parameters, "added_parameters": added_parameters,
        "updated_new_parameter_slices": added_parameters, "device": str(device),
        "anchor_weight": args.anchor_weight, "anchor_prompts": anchor_prompts,
        "git_provenance": source,
    }
    write_json(args.output / "manifest.json", manifest)
    write_json(args.output / "initial.json", initial_metrics)

    for step in range(args.steps):
        batch = select_batch(new, old, corpus, seed=args.seed + step, batch=args.batch, length=96)
        extra_loss = None
        if anchors:
            chosen = random.Random(args.seed + 1000000 + step).choices(anchors, k=args.batch // 2)
            rows, target_blocks = zip(*chosen, strict=True)
            target_logits = torch.cat(target_blocks).to(device)
            extra_loss = partial(anchor_kl, rows=rows, targets=target_logits, device=device, weight=args.anchor_weight)
        for name, model in models.items():
            recent[name] = train_step(model, optimizers[name], scalers[name], batch, device,
                                      extra_loss=extra_loss if name == "new_weights_only" else None)
        if (step + 1) % args.interval == 0 or step + 1 == args.steps:
            metrics = {name: evaluate(model, tokenizer, corpus, cases, device, full=True)
                       for name, model in models.items()}
            history.append({"step": step + 1, "elapsed_seconds": monotonic() - start,
                            "loss": recent, "results": metrics})
            write_json(args.output / "evaluations.json", history)
            write_json(args.output / "progress.json", {
                "phase": "running", "steps_completed": step + 1, "steps_total": args.steps,
                "elapsed_seconds": monotonic() - start, "recent_loss": recent,
            })

    changed_old = old_weight_differences(grown, original_state, old_width)
    report = {
        "phase": "complete", "started_utc": started_utc, "elapsed_seconds": monotonic() - start,
        "manifest": manifest, "initial": initial_metrics, "evaluations": history,
        "old_backbone_parameter_differences": changed_old,
        "old_backbone_unchanged": not changed_old,
        "new_slice_update_l2": growth_delta(grown, old_width, initial_up, initial_down),
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
    }
    write_json(args.output / "report.json", report)
    write_json(args.output / "progress.json", {
        "phase": "complete", "steps_completed": args.steps, "steps_total": args.steps,
        "elapsed_seconds": report["elapsed_seconds"], "old_backbone_unchanged": not changed_old,
    })
    for hook in hooks:
        hook.remove()


if __name__ == "__main__":
    main()
