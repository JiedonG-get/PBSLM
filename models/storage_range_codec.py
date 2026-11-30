"""Integer arithmetic coding with a fixed finite-precision probability table."""

from bisect import bisect_right

import numpy as np


TOTAL = 4096
TOP = (1 << 32) - 1
HALF = 1 << 31
QUARTER = 1 << 30
THREE_QUARTERS = 3 * QUARTER


def cumulative(logits):
    """Quantize softmax to integer counts with at least one count per symbol."""
    probabilities = logits.detach().cpu().double().softmax(dim=-1).numpy()
    count = probabilities.shape[-1]
    edges = np.floor(probabilities.cumsum(axis=-1)[..., :-1] * (TOTAL - count)).astype(np.int32)
    edges += np.arange(1, count, dtype=np.int32)
    zeros = np.zeros((*edges.shape[:-1], 1), dtype=np.int32)
    return np.concatenate((zeros, edges, zeros + TOTAL), axis=-1)


class Encoder:
    def __init__(self):
        self.low, self.high, self.pending = 0, TOP, 0
        self.output = bytearray()
        self.byte, self.filled = 0, 0

    def bit(self, bit):
        self.byte = (self.byte << 1) | bit
        self.filled += 1
        if self.filled == 8:
            self.output.append(self.byte)
            self.byte, self.filled = 0, 0

    def emit(self, bit):
        self.bit(bit)
        for _ in range(self.pending):
            self.bit(bit ^ 1)
        self.pending = 0

    def symbol(self, value, cdf):
        width = self.high - self.low + 1
        self.high = self.low + width * int(cdf[value + 1]) // TOTAL - 1
        self.low += width * int(cdf[value]) // TOTAL
        while True:
            if self.high < HALF:
                self.emit(0)
            elif self.low >= HALF:
                self.emit(1)
                self.low -= HALF
                self.high -= HALF
            elif self.low >= QUARTER and self.high < THREE_QUARTERS:
                self.pending += 1
                self.low -= QUARTER
                self.high -= QUARTER
            else:
                break
            self.low <<= 1
            self.high = (self.high << 1) | 1

    def finish(self):
        self.pending += 1
        self.emit(int(self.low >= QUARTER))
        if self.filled:
            self.output.append(self.byte << (8 - self.filled))
        return bytes(self.output)


class Decoder:
    def __init__(self, raw):
        self.raw, self.offset = raw, 0
        self.low, self.high, self.code = 0, TOP, 0
        for _ in range(32):
            self.code = (self.code << 1) | self.bit()

    def bit(self):
        byte, bit = divmod(self.offset, 8)
        self.offset += 1
        return (self.raw[byte] >> (7 - bit)) & 1 if byte < len(self.raw) else 0

    def symbol(self, cdf):
        width = self.high - self.low + 1
        target = ((self.code - self.low + 1) * TOTAL - 1) // width
        value = bisect_right(cdf, target) - 1
        self.high = self.low + width * int(cdf[value + 1]) // TOTAL - 1
        self.low += width * int(cdf[value]) // TOTAL
        while True:
            if self.high < HALF:
                offset = 0
            elif self.low >= HALF:
                offset = HALF
            elif self.low >= QUARTER and self.high < THREE_QUARTERS:
                offset = QUARTER
            else:
                break
            self.low = (self.low - offset) << 1
            self.high = ((self.high - offset) << 1) | 1
            self.code = ((self.code - offset) << 1) | self.bit()
        return value
