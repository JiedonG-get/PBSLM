"""Test protected readout expansion on a frozen PBSLM checkpoint."""

import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from models.duplex_lm import file_sha256, load_checkpoint
from models.protected_residual import GrowingReadout
from runtime.duplex_tokens import DuplexTokenizer
from training.train_duplex_text import TextBatches


STATIONS = (
    "Birch Fen", "Ashwick", "Rook Bay", "Mallow Rise", "Tern Stone", "Russet Mill",
    "Alder Cross", "Slate Mere", "Cedar Quay", "Ivy Bend", "Lime Vale", "Thorn Reed",
)


@torch.no_grad()
def prompt_states(model, tokenizer, template):
    states = []
    for station in STATIONS:
        tokens = torch.tensor([tokenizer.encode(template.format(station=station))])
        hidden, _ = model.encode(tokens)
        states.append(hidden[0, -1].double())
    return torch.stack(states)


@torch.no_grad()
def text_states(model, corpus, partition, count):
    generator = torch.Generator().manual_seed(9317)
    states, labels = [], []
    for language in ("en", "zh"):
        tokens = corpus.draws(language, partition, length=64, count=count, generator=generator)
        hidden, _ = model.encode(tokens[:, :-1])
        states.append(hidden.flatten(0, 1).double())
        labels.append(tokens[:, 1:].reshape(-1))
    return torch.cat(states), torch.cat(labels)


def accuracy(logits, targets):
    return int(logits.argmax(dim=-1).eq(targets).sum())


def nll(logits, targets):
    return float(F.cross_entropy(logits, targets))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replay-weight", type=float, default=0.0)
    args = parser.parse_args()
    if not math.isfinite(args.replay_weight) or args.replay_weight < 0:
        parser.error("replay weight must be finite and nonnegative")
    torch.set_num_threads(2)
    torch.manual_seed(4103)
    corpus = TextBatches(args.corpus)
    tokenizer = DuplexTokenizer.load(corpus.tokenizer_path)
    model, checkpoint = load_checkpoint(args.checkpoint, corpus.tokenizer_path)
    del checkpoint
    model.eval()
    anchors, _ = text_states(model, corpus, "validation", 4)
    heldout, text_targets = text_states(model, corpus, "test", 2)
    train = torch.cat([
        prompt_states(model, tokenizer, "The locked compartment assigned to {station} is"),
        prompt_states(model, tokenizer, "At {station}, pick the compartment marked"),
    ])
    test = prompt_states(model, tokenizer, "Which compartment should we use at {station}? The answer is")
    compartments = [tokenizer.encode(answer) for answer in (" A", " B")]
    if any(len(tokens) != 1 for tokens in compartments):
        raise ValueError("this probe requires single-token compartment labels")
    assignment = torch.randperm(len(STATIONS)) % 2
    labels = torch.tensor([tokens[0] for tokens in compartments])[assignment]

    feature_dim = model.config.width
    base = nn.Linear(feature_dim, model.config.vocab, bias=False, dtype=torch.float64)
    with torch.no_grad():
        base.weight.copy_(model.tokens.weight)
    readout = GrowingReadout(base, feature_dim, model.config.vocab)
    raw_rank = int(torch.linalg.matrix_rank(anchors))
    branch = readout.grow(anchors, 32, lifted_features=feature_dim)
    with torch.no_grad():
        reference_test = base(test)
        reference_text = base(heldout)
        reference_anchors = base(anchors)
        if args.replay_weight:
            replay, _ = text_states(model, corpus, "train", 2)
            replay_targets = base(replay).softmax(-1)
    optimizer = torch.optim.Adam(branch.parameters(), lr=0.003)
    replay_generator = torch.Generator().manual_seed(51924)
    for _ in range(240):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(readout(train), labels.repeat(2))
        if args.replay_weight:
            indices = torch.randint(len(replay), (16,), generator=replay_generator)
            replay_loss = F.kl_div(readout(replay[indices]).log_softmax(-1), replay_targets[indices],
                                   reduction="batchmean")
            loss = loss + args.replay_weight * replay_loss
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        new_text = readout(heldout)
        report = {
            "checkpoint_sha256": file_sha256(args.checkpoint),
            "corpus_manifest_sha256": corpus.digest,
            "anchor_count": len(anchors),
            "backbone_feature_dim": feature_dim,
            "anchor_rank_before_lifting": raw_rank,
            "feature_dim_after_lifting": branch.basis.shape[0],
            "nullspace_dim_after_lifting": branch.basis.shape[1],
            "added_parameters": sum(p.numel() for p in branch.parameters()),
            "trained_parameters": sum(p.numel() for p in branch.parameters() if p.requires_grad),
            "training_examples": len(train),
            "steps": 240,
            "replay_weight": args.replay_weight,
            "training_correct": accuracy(readout(train), labels.repeat(2)),
            "unseen_template_count": len(test),
            "unseen_template_correct_before": accuracy(reference_test, labels),
            "unseen_template_correct_after": accuracy(readout(test), labels),
            "anchor_max_logit_drift": float((readout(anchors) - reference_anchors).abs().max()),
            "unprotected_token_count": len(heldout),
            "unprotected_top1_changes": int((new_text.argmax(-1) != reference_text.argmax(-1)).sum()),
            "unprotected_nll_before": nll(reference_text, text_targets),
            "unprotected_nll_after": nll(new_text, text_targets),
        }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
