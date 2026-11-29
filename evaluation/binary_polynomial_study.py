"""Compare executable binary rules with exact literal storage and unseen inputs."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import zlib

import numpy as np

from evaluation.coded_risk import risk_upper
from evaluation.provenance import capture
from models.binary_polynomial_memory import PolynomialConstraints, decode, encode, monomials, truth_table
from training.train_duplex_text import write_json


def trial(table, clean, permutation, variables, fit_count):
    model = PolynomialConstraints(variables, 2)
    for address in permutation[:fit_count]:
        model.observe(int(address), int(table[address]))
    errors = accepted = 0
    for address in permutation[2048:8192]:
        guess = model.answer(int(address))
        if guess is not None:
            accepted += 1
            errors += guess != clean[address]
    return {"examples_seen": fit_count, "constraint_rank": len(model.pivots), "consistent": model.consistent,
            "heldout": 6144, "accepted": accepted, "errors": int(errors),
            "error_upper_95": risk_upper(int(errors), accepted, .05) if accepted else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    variables, degree, seed = 20, 2, 179385
    rng = np.random.default_rng(seed)
    terms = monomials(variables, degree)
    clean = truth_table(variables, terms, rng.integers(0, 256, len(terms), dtype=np.uint8))
    independent = rng.integers(0, 256, len(clean), dtype=np.uint8)
    permutation = rng.permutation(len(clean))
    cases = []
    for rate in (0, .001, .01, .10, .30, 1.):
        table = clean.copy() if rate < 1 else independent.copy()
        if 0 < rate < 1:
            altered = rng.choice(len(table), round(rate * len(table)), replace=False)
            table[altered] ^= rng.integers(1, 256, len(altered), dtype=np.uint8)
        start = perf_counter()
        packed, exceptions = encode(table, variables, degree)
        seconds = perf_counter() - start
        np.testing.assert_array_equal(decode(packed), table)
        result = {"replacement_fraction": rate, "known_bytes": len(table), "exact_values_verified": len(table),
                  "sha256": sha256(packed).hexdigest(), "binary_rule_bytes": len(packed),
                  "literal_zlib_bytes": len(zlib.compress(table.tobytes(), 6)), "compile_seconds": seconds,
                  "rule_residual_addresses": exceptions, "selected_literal": packed[6] == 0,
                  "heldout_clean": [trial(table, table, permutation, variables, n) for n in (64, 192, 400)]}
        cases.append(result)
        print(result, flush=True)
    write_json(args.output, {"phase": "finished", "variables": variables, "degree": degree, "seed": seed,
                             "trainable_boolean_coefficients": len(terms) * 8, "gpu_bytes": 0, "cases": cases,
                             "provenance": capture(("evaluation/binary_polynomial_study.py", "models/binary_polynomial_memory.py",
                                                     "runtime/bit_evidence.py"))})


if __name__ == "__main__":
    main()
