"""Learn Boolean programs by inspecting selected subcube addresses."""

import argparse
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from evaluation.coded_risk import risk_upper
from evaluation.provenance import capture
from models.binary_polynomial_memory import majority_byte, monomials, truth_table
from training.train_duplex_text import write_json


def submasks(mask):
    result = [0]
    current = mask
    while current:
        result.append(current)
        current = (current - 1) & mask
    return tuple(result)


def spread(address, free):
    result = 0
    for index, bit in enumerate(free):
        if address & (1 << index):
            result |= bit
    return result


def learn(read, variables, degree, repeats, seed):
    """Recover the highest-degree coefficients first using sampled finite differences."""
    rng = random.Random(seed)
    masks = monomials(variables, degree)
    coefficients = {}
    for mask in reversed(masks):
        higher = [(key, value) for key, value in coefficients.items() if key.bit_count() > mask.bit_count()]
        free = [1 << bit for bit in range(variables) if not (mask & (1 << bit))]
        corners = submasks(mask)
        free_addresses = rng.sample(range(1 << len(free)), repeats)
        observations = []
        for address in free_addresses:
            base = spread(address, free)
            derivative = 0
            for corner in corners:
                row = base | corner
                value = read(row)
                for term, coefficient in higher:
                    if row & term == term:
                        value ^= coefficient
                derivative ^= value
            observations.append(derivative)
        coefficients[mask] = majority_byte(np.asarray(observations, dtype=np.uint8))
    return np.asarray([coefficients[term] for term in masks], dtype=np.uint8)


def run(variables, degree, seed):
    rng = np.random.default_rng(seed)
    terms = monomials(variables, degree)
    coefficients = rng.integers(0, 256, len(terms), dtype=np.uint8)
    clean = truth_table(variables, terms, coefficients)
    results = []
    for fraction in (0., .001, .01, .10, .30, 1.):
        rows = clean.copy()
        positions = rng.choice(len(rows), round(fraction * len(rows)), replace=False)
        rows[positions] ^= rng.integers(1, 256, len(positions), dtype=np.uint8)
        for repeats in (3, 15, 51):
            observed = {}

            def read(address):
                if address not in observed:
                    observed[address] = int(rows[address])
                return observed[address]

            began = perf_counter()
            learned = learn(read, variables, degree, repeats, seed + repeats)
            predicted = truth_table(variables, terms, learned)
            unobserved = np.ones(len(rows), dtype=bool)
            unobserved[list(observed)] = False
            unknown = np.flatnonzero(unobserved)
            heldout = np.random.default_rng(seed + 71).choice(unknown, min(6144, len(unknown)), replace=False)
            source_errors = int(np.count_nonzero(predicted[heldout] != rows[heldout]))
            latent_errors = int(np.count_nonzero(predicted[heldout] != clean[heldout]))
            row = {"random_exception_fraction": fraction, "repeats": repeats, "observed_distinct_addresses": len(observed),
                   "coefficients_wrong_bytes": int(np.count_nonzero(learned != coefficients)), "heldout_addresses": len(heldout),
                   "errors_on_written_values": source_errors, "errors_on_latent_program": latent_errors,
                   "written_value_error_upper_95": risk_upper(source_errors, len(heldout), .05),
                   "elapsed_seconds": perf_counter() - began}
            results.append(row)
            print(row, flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    variables, degree, seed = 20, 2, 84341
    write_json(args.output, {"phase": "finished", "variables": variables, "degree": degree, "seed": seed,
                             "cases": run(variables, degree, seed), "gpu_bytes": 0,
                             "provenance": capture(("evaluation/binary_rule_queries.py", "models/binary_polynomial_memory.py"))})


if __name__ == "__main__":
    main()
