"""Grow a neural readout with dense residuals that vanish on protected states."""

import torch
from torch import nn
from torch.nn import functional as F


class ProtectedResidual(nn.Module):
    """A trainable interaction between the full input and its unprotected projection."""

    def __init__(self, basis, width, outputs, lift=None):
        super().__init__()
        self.register_buffer("basis", basis.detach().clone())
        self.lift = lift
        options = {"device": basis.device, "dtype": basis.dtype}
        self.features = nn.Linear(basis.shape[0], width, **options)
        self.projected = nn.Linear(basis.shape[1], width, bias=False, **options)
        self.output = nn.Linear(width, outputs, bias=False, **options)
        nn.init.zeros_(self.output.weight)

    def forward(self, states):
        if self.lift is not None:
            states = torch.cat((states, F.relu(self.lift(states))), dim=-1)
        coefficients = self.projected(states @ self.basis)
        return self.output(F.relu(self.features(states)) * coefficients)


class GrowingReadout(nn.Module):
    """Add a residual while freezing all readouts from previous rounds."""

    def __init__(self, base, feature_dim, outputs):
        super().__init__()
        self.base = base
        self.feature_dim = feature_dim
        self.outputs = outputs
        self.branches = nn.ModuleList()

    def forward(self, states):
        output = self.base(states)
        for branch in self.branches:
            output = output + branch(states)
        return output

    @torch.no_grad()
    def grow(self, protected, width, *, lifted_features=0):
        """Return a zero-initialized branch or raise when the protected span is saturated."""
        if (protected.ndim != 2 or protected.shape[1] != self.feature_dim
                or not protected.is_floating_point() or not torch.isfinite(protected).all()):
            raise ValueError("expected a finite floating-point matrix of protected states")
        if type(width) is not int or width < 1:
            raise ValueError("branch width must be a positive integer")
        if type(lifted_features) is not int or lifted_features < 0:
            raise ValueError("lifted feature count must be a nonnegative integer")
        lift = None
        if lifted_features:
            lift = nn.Linear(
                self.feature_dim, lifted_features, device=protected.device, dtype=protected.dtype,
            ).requires_grad_(False)
            protected = torch.cat((protected, F.relu(lift(protected))), dim=-1)
        feature_dim = protected.shape[1]
        if len(protected):
            matrix = protected.double()
            _, values, right = torch.linalg.svd(matrix, full_matrices=len(matrix) < feature_dim)
            tolerance = max(matrix.shape) * torch.finfo(matrix.dtype).eps * values[0]
            rank = int((values > tolerance).sum())
            basis = right[rank:].T.to(protected).contiguous()
        else:
            basis = torch.eye(feature_dim, device=protected.device, dtype=protected.dtype)
        if not basis.shape[1]:
            raise ValueError("protected states span the input. Grow the representation before adding a residual")
        branch = ProtectedResidual(basis, width, self.outputs, lift=lift)
        self.requires_grad_(False)
        self.branches.append(branch)
        return branch
