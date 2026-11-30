"""Dense, function-preserving feed-forward expansion of a PBSLM checkpoint."""

from dataclasses import replace

import torch
from torch import nn

from models.duplex_lm import DuplexLM


@torch.no_grad()
def widen_feed_forward(model, extra):
    """Add active FFN capacity, initially contributing zero to the residual stream."""
    if not isinstance(model, DuplexLM) or type(extra) is not int or extra < 1:
        raise ValueError("widening requires a DuplexLM and a positive count")
    width = model.blocks[0].up.out_features
    for block in model.blocks:
        original_up, original_down = block.up, block.down
        up = nn.Linear(original_up.in_features, width + extra, bias=False,
                       device=original_up.weight.device, dtype=original_up.weight.dtype)
        down = nn.Linear(width + extra, original_down.out_features, bias=False,
                         device=original_down.weight.device, dtype=original_down.weight.dtype)
        up.weight[:width].copy_(original_up.weight)
        down.weight.zero_()
        down.weight[:, :width].copy_(original_down.weight)
        block.up, block.down = up, down
    model.config = replace(model.config, ffn_width=width + extra)
