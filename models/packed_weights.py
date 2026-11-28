"""Row-group weight compression with bounded tile reconstruction at inference."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize


@torch.no_grad()
def quantize_groups(weight, bits, group_size):
    limit = (1 << (bits - 1)) - 1
    padding = (-weight.size(1)) % group_size
    padded = F.pad(weight.float(), (0, padding))
    groups = padded.reshape(weight.size(0), -1, group_size)
    scales = (groups.abs().amax(-1) / limit).clamp_min(2 ** -24).half()
    codes = (groups / scales.float().unsqueeze(-1)).round().clamp(-limit, limit)
    return codes, scales


class QuantizedWeight(nn.Module):
    """Use packed forward values and straight-through gradients to master weights."""

    def __init__(self, bits, group_size):
        super().__init__()
        self.bits = bits
        self.group_size = group_size

    def forward(self, weight):
        codes, scales = quantize_groups(weight, self.bits, self.group_size)
        quantized = (codes * scales.float().unsqueeze(-1)).half().float().flatten(1)[:, :weight.size(1)]
        return weight + (quantized.to(weight.dtype) - weight).detach()


def quantize_for_training(model, *, bits=4, group_size=32):
    if bits not in (4, 8) or group_size < 2 or group_size % 2:
        raise ValueError("use int4 or int8 with an even group size")
    for module in tuple(model.modules()):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            parametrize.register_parametrization(module, "weight", QuantizedWeight(bits, group_size))


def restore_master_weights(model):
    for module in tuple(model.modules()):
        if parametrize.is_parametrized(module, "weight"):
            parametrize.remove_parametrizations(module, "weight", leave_parametrized=False)


class PackedMatrix(nn.Module):
    def __init__(self, rows, columns, *, bits, group_size, tile_rows):
        super().__init__()
        if bits not in (4, 8) or group_size < 2 or group_size % 2 or tile_rows < 1:
            raise ValueError("use int4 or int8, a positive even group size, and positive tile rows")
        self.rows = rows
        self.columns = columns
        self.bits = bits
        self.group_size = group_size
        self.tile_rows = tile_rows
        self.cuda_fused = False
        groups = (columns + group_size - 1) // group_size
        self.register_buffer("codes", torch.empty(rows, groups * group_size * bits // 8, dtype=torch.uint8))
        self.register_buffer("scales", torch.empty(rows, groups, dtype=torch.float16))

    @torch.no_grad()
    def pack(self, weight):
        ceiling = (1 << (self.bits - 1)) - 1
        codes, scales = quantize_groups(weight, self.bits, self.group_size)
        codes = (codes.reshape(self.rows, -1) + ceiling).to(torch.uint8)
        if self.bits == 4:
            codes = codes[:, 0::2] | (codes[:, 1::2] << 4)
        self.codes.copy_(codes)
        self.scales.copy_(scales)

    def _unpack(self, codes, scales, dtype):
        leading = codes.shape[:-1]
        if self.bits == 4:
            codes = torch.stack((codes & 15, codes >> 4), dim=-1).flatten(-2)
        ceiling = (1 << (self.bits - 1)) - 1
        values = codes.to(dtype).reshape(*leading, scales.size(-1), self.group_size) - ceiling
        return (values * scales.to(dtype).unsqueeze(-1)).flatten(-2)[..., :self.columns]

    def forward(self, x, bias=None):
        if (self.cuda_fused and x.is_cuda and x.dtype in (torch.float16, torch.float32)
                and 0 < x.numel() <= 8 * self.columns and self.columns <= 4096
                and not torch.is_grad_enabled()):
            from models.cuda_packed_projection import project

            return project(self, x, bias)
        tiles = []
        for start in range(0, self.rows, self.tile_rows):
            end = min(start + self.tile_rows, self.rows)
            weight = self._unpack(self.codes[start:end], self.scales[start:end], x.dtype)
            tiles.append(F.linear(x, weight, None if bias is None else bias[start:end]))
        return tiles[0] if len(tiles) == 1 else torch.cat(tiles, dim=-1)

    def lookup(self, ids, dtype):
        return self._unpack(self.codes[ids], self.scales[ids], dtype)


class PackedLinear(nn.Module):
    def __init__(self, original, options, *, pack):
        super().__init__()
        self.matrix = PackedMatrix(original.out_features, original.in_features, **options)
        self.register_buffer("bias", None if original.bias is None else original.bias.detach().clone())
        if pack:
            self.matrix.pack(original.weight)

    def forward(self, x):
        return self.matrix(x, self.bias)


class PackedEmbedding(nn.Module):
    def __init__(self, original, options, *, pack):
        super().__init__()
        self.matrix = PackedMatrix(original.num_embeddings, original.embedding_dim, **options)
        self.register_buffer("output_type", torch.empty(0, dtype=original.weight.dtype))
        if pack:
            self.matrix.pack(original.weight)

    def forward(self, ids):
        return self.matrix.lookup(ids, self.output_type.dtype)

    def project(self, x):
        return self.matrix(x)


def pack_modules(model, *, bits, group_size, tile_rows, pack=True):
    """Replace linear layers and the tied embedding without keeping dense copies."""
    options = dict(bits=bits, group_size=group_size, tile_rows=tile_rows)
    for name, child in model.named_children():
        if isinstance(child, nn.Linear):
            model.add_module(name, PackedLinear(child, options, pack=pack))
        elif isinstance(child, nn.Embedding):
            model.add_module(name, PackedEmbedding(child, options, pack=pack))
        else:
            pack_modules(child, **options, pack=pack)
    return model



def use_fused_cuda(model):
    """Enable the CUDA single-token implementation for existing packed matrices."""
    for matrix in model.modules():
        if isinstance(matrix, PackedMatrix):
            matrix.cuda_fused = True
    return model
