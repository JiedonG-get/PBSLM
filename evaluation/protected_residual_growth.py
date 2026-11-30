"""Measure protected readout growth on two successive interaction rules."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from models.protected_residual import GrowingReadout


def grid(axis, second, third):
    return torch.cartesian_prod(torch.tensor(axis), torch.tensor(second), torch.tensor(third))


def target(states):
    a, b, c = states.unbind(dim=-1)
    return a + 2 * a * b + c * (b - a)


def train_growth(model, protected, training, steps, width):
    branch = model.grow(protected, width)
    optimizer = torch.optim.Adam(branch.parameters(), lr=0.015)
    labels = target(training)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = (model(training).squeeze(-1) - labels).square().mean()
        loss.backward()
        optimizer.step()
    return branch


@torch.no_grad()
def measure(model, points, labels=None):
    if labels is None:
        labels = target(points)
    error = model(points).squeeze(-1) - labels
    return {"mse": error.square().mean().item(), "max_abs_error": error.abs().max().item()}


def experiment(seed, width, steps, constrained):
    torch.manual_seed(seed)
    base = nn.Linear(3, 1, bias=False)
    with torch.no_grad():
        base.weight.copy_(torch.tensor([[1., 0., 0.]]))
    model = GrowingReadout(base, feature_dim=3, outputs=1)
    train_axis = [-1., -.5, .5, 1.]
    validation_axis = [-.9, -.7, -.3, -.1, .1, .3, .7, .9]
    old = grid(validation_axis, [0.], [0.])
    first_test = grid(validation_axis, validation_axis, [0.])
    second_test = grid(validation_axis, validation_axis, validation_axis)
    first_train = grid(train_axis, train_axis, [0.])
    second_train = grid(train_axis, train_axis, train_axis)
    empty = torch.empty((0, 3))
    basis = torch.eye(3)

    old_baseline = model(old).detach().squeeze(-1)
    first = train_growth(model, basis[:1] if constrained else empty, first_train, steps, width)
    first_measure = measure(model, first_test)
    first_baseline = model(first_test).detach().squeeze(-1)
    first_residual = sum(p.numel() for p in first.parameters())
    second = train_growth(model, basis[:2] if constrained else empty, second_train, steps, width)
    return {
        "seed": seed,
        "first_parameters": first_residual,
        "second_parameters": sum(p.numel() for p in second.parameters()),
        "first_projection_dim": first.basis.shape[1],
        "second_projection_dim": second.basis.shape[1],
        "first_unseen": first_measure,
        "first_unseen_after_second": measure(model, first_test),
        "original_output_drift": measure(model, old, old_baseline)["max_abs_error"],
        "first_output_drift": measure(model, first_test, first_baseline)["max_abs_error"],
        "second_unseen": measure(model, second_test),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 43])
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--width", type=int, default=48)
    args = parser.parse_args()
    if min(args.width, args.steps) < 1:
        parser.error("steps and width must be positive")
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    report = {
        "torch": str(torch.__version__),
        "steps_per_phase": args.steps,
        "branch_width": args.width,
        "protected": [experiment(seed, args.width, args.steps, True) for seed in args.seeds],
        "unconstrained": [experiment(seed, args.width, args.steps, False) for seed in args.seeds],
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
