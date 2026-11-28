"""CUDA single-token projection that reads quantized weights in small tiles."""

import torch
import triton
from triton import language as tl


@triton.jit
def _project(
    X, Codes, Scales, Bias, Output, N: tl.constexpr, K: tl.constexpr,
    PACKED_COLUMNS: tl.constexpr, SCALE_COLUMNS: tl.constexpr,
    GROUP: tl.constexpr, BITS: tl.constexpr, HAS_BIAS: tl.constexpr,
    ROWS: tl.constexpr, FEATURES: tl.constexpr,
):
    stream = tl.program_id(0)
    rows = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    columns = tl.arange(0, FEATURES)
    x = tl.load(X + stream * K + columns, columns < K, 0).to(tl.float32)
    valid = (rows[:, None] < N) & (columns[None, :] < K)
    code = tl.load(Codes + rows[:, None] * PACKED_COLUMNS + columns[None, :] * BITS // 8,
                   valid, 0).to(tl.int32)
    if BITS == 4:
        code = (code >> ((columns[None, :] & 1) * 4)) & 15
    scale = tl.load(Scales + rows[:, None] * SCALE_COLUMNS + columns[None, :] // GROUP,
                    valid, 0).to(tl.float32)
    weights = (code - ((1 << (BITS - 1)) - 1)).to(tl.float32) * scale
    # Match the FP16 weight reconstruction used by the portable implementation.
    if X.dtype.element_ty == tl.float16:
        weights = weights.to(tl.float16).to(tl.float32)
    total = tl.sum(weights * x[None, :], axis=1)
    if HAS_BIAS:
        total += tl.load(Bias + rows, rows < N, 0).to(tl.float32)
    tl.store(Output + stream * N + rows, total, rows < N)


def project(matrix, x, bias):
    flat = x.reshape(-1, matrix.columns).contiguous()
    out = torch.empty((flat.size(0), matrix.rows), device=x.device, dtype=x.dtype)
    rows = 4
    grid = (flat.size(0), triton.cdiv(matrix.rows, rows))
    _project[grid](
        flat, matrix.codes, matrix.scales, bias if bias is not None else out, out,
        matrix.rows, matrix.columns, matrix.codes.size(1), matrix.scales.size(1),
        matrix.group_size, matrix.bits, bias is not None, rows, triton.next_power_of_2(matrix.columns),
        num_warps=4,
    )
    return out.reshape(*x.shape[:-1], matrix.rows)
