"""Encode integer truth tables with Boolean polynomials and exact XOR residuals."""

from functools import lru_cache
from itertools import combinations
from struct import Struct

import numpy as np

from runtime.bit_evidence import BitEvidence


HEADER = Struct("<4sBBB")
LENGTH = Struct("<I")


@lru_cache(maxsize=32)
def monomials(variables, degree):
    if not 1 <= variables <= 20 or not 0 <= degree <= min(variables, 3):
        raise ValueError("use 1 to 20 binary variables and degree at most three")
    return tuple(sum(1 << bit for bit in factors)
                 for order in range(degree + 1) for factors in combinations(range(variables), order))


def truth_table(variables, terms, coefficients):
    table = np.zeros(1 << variables, dtype=np.uint8)
    table[list(terms)] = coefficients
    for bit in range(variables):
        stride = 1 << bit
        blocks = table.reshape(-1, 2 * stride)
        blocks[:, stride:] ^= blocks[:, :stride]
    return table


def vector(address, terms):
    return sum(1 << index for index, mask in enumerate(terms) if address & mask == mask)


class PolynomialConstraints:
    """Exact partial observations. Predict only when every feasible polynomial agrees."""

    def __init__(self, variables, degree):
        self.variables = variables
        self.terms = monomials(variables, degree)
        self.pivots = {}
        self.consistent = True

    def _reduce(self, mask, value):
        while mask:
            pivot = mask.bit_length() - 1
            row = self.pivots.get(pivot)
            if row is None:
                break
            mask ^= row[0]
            value ^= row[1]
        return mask, value

    def observe(self, address, value):
        if not 0 <= address < 1 << self.variables or not 0 <= value <= 255:
            raise ValueError("observation must fit the address and byte domain")
        mask, residual = self._reduce(vector(address, self.terms), int(value))
        if mask:
            self.pivots[mask.bit_length() - 1] = mask, residual
        elif residual:
            self.consistent = False

    def answer(self, address):
        if not self.consistent or not 0 <= address < 1 << self.variables:
            return None
        remainder, value = self._reduce(vector(address, self.terms), 0)
        return None if remainder else value


def majority_byte(values):
    twice = len(values) / 2
    return sum((1 << bit) for bit in range(8) if np.count_nonzero(values & (1 << bit)) > twice)


def estimate(values, variables, degree):
    """Decode a low-degree component by majority over all higher-order differences."""
    terms = monomials(variables, degree)
    coefficients = np.zeros(len(terms), dtype=np.uint8)
    residual = values.copy()
    addresses = np.arange(len(residual), dtype=np.uint32)
    for order in range(degree, -1, -1):
        indices = [index for index, mask in enumerate(terms) if mask.bit_count() == order]
        for index in indices:
            mask = terms[index]
            free = addresses[addresses & mask == 0]
            differences = residual[free].copy()
            subset = mask
            while subset:
                differences ^= residual[free | subset]
                subset = (subset - 1) & mask
            coefficients[index] = majority_byte(differences)
        layer = coefficients[indices]
        residual ^= truth_table(variables, [terms[index] for index in indices], layer)
    return coefficients, residual


def encode(values, variables, degree=2):
    terms = monomials(variables, degree)
    if values.shape != (1 << variables,) or values.dtype != np.uint8:
        raise ValueError("expected a full address table of integer bytes")
    coefficients, residual = estimate(values, variables, degree)
    planes = []
    for bit in range(8):
        positions = np.flatnonzero(residual & (1 << bit))
        plane = BitEvidence.from_indexes(len(values), positions).dumps()
        planes.append(LENGTH.pack(len(plane)) + plane)
    program = HEADER.pack(b"PBP1", variables, degree, 1) + coefficients.tobytes() + b"".join(planes)
    raw = HEADER.pack(b"PBP1", variables, degree, 0) + values.tobytes()
    return min(program, raw, key=len), int(np.count_nonzero(residual))


def decode(data):
    if len(data) < HEADER.size:
        raise ValueError("missing polynomial memory header")
    magic, variables, degree, mode = HEADER.unpack_from(data)
    if magic != b"PBP1" or mode not in (0, 1):
        raise ValueError("unknown polynomial memory encoding")
    terms = monomials(variables, degree)
    size = 1 << variables
    if mode == 0:
        if len(data) != HEADER.size + size:
            raise ValueError("invalid raw memory size")
        return np.frombuffer(data, dtype=np.uint8, offset=HEADER.size).copy()
    cursor = HEADER.size + len(terms)
    if len(data) < cursor:
        raise ValueError("missing polynomial coefficients")
    coefficients = np.frombuffer(data, dtype=np.uint8, count=len(terms), offset=HEADER.size)
    table = truth_table(variables, terms, coefficients)
    for bit in range(8):
        if len(data) < cursor + LENGTH.size:
            raise ValueError("missing residual length")
        length, = LENGTH.unpack_from(data, cursor)
        cursor += LENGTH.size
        plane = BitEvidence.loads(data[cursor:cursor + length])
        if plane.size != size:
            raise ValueError("residual plane address universe differs from polynomial memory")
        positions = np.fromiter(plane.positions(), dtype=np.intp)
        table[positions] ^= 1 << bit
        cursor += length
    if cursor != len(data):
        raise ValueError("trailing bytes in polynomial memory")
    return table
