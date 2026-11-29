"""Independently reopen all learned archives and inspect shared data splits."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from evaluation.learned_storage_data import FAMILIES, PREFIX, WIDTH
from evaluation.learned_storage_study import decode
from models.file_hash import file_sha256
from models.learned_storage import METHODS
from training.train_duplex_text import write_json


def measure(values, predictions):
    matches = predictions == values[:, PREFIX:]
    return {"values": int(matches.size), "correct_values": int(matches.sum()), "records": len(matches),
            "exact_records": int(matches.all(axis=-1).sum())}


def controls(values):
    prefix = values[:, :PREFIX]
    periods = np.full(len(values), PREFIX)
    for period in range(PREFIX - 1, 0, -1):
        repeated = (prefix[:, period:] == prefix[:, :-period]).all(axis=1)
        controlled = repeated & (period <= PREFIX // 2)
        periods[controlled] = period
    repeating = prefix[np.arange(len(values))[:, None], np.arange(PREFIX, WIDTH)[None, :] % periods[:, None]]
    majorities = np.asarray([np.bincount(row, minlength=16).argmax() for row in prefix])
    return {"copy_last": measure(values, prefix[:, -1:]), "majority_in_prefix": measure(values, majorities[:, None]),
            "shortest_observed_period": measure(values, repeating)}


@torch.no_grad()
def audit(args):
    report = json.loads((args.archive / "report.json").read_bytes())
    data_hash = file_sha256(args.data)
    if report["data_sha256"] != data_hash:
        raise ValueError("benchmark report describes different frozen data")
    with np.load(args.data) as source:
        records = {}
        for name in ("train", "validation", "test"):
            array = source[f"{name}_values"]
            identity = {bytes(row) for row in array}
            if len(identity) != len(array):
                raise ValueError(f"duplicate record inside {name}")
            records[name] = identity
        if sum(map(len, records.values())) != len(set.union(*records.values())):
            raise ValueError("duplicate record across partitions")
        test, families = source["test_values"], source["test_families"]
    verified = []
    tested_families = report.get("evaluated_families", FAMILIES)
    for method in (value for value in METHODS if value in report["methods"]):
        weights = args.weights / f"{'ar' if method == 'ttt' else method}.npz"
        if file_sha256(weights) != report["methods"][method]["weight_sha256"]:
            raise ValueError(f"{method} weights differ from their report")
        for label, family in enumerate(tested_families):
            artifact = args.archive / f"{method}-{family}.pls"
            receipt = report["methods"][method]["by_family"][family]
            if file_sha256(artifact) != receipt["archive_sha256"] or artifact.stat().st_size != receipt["actual_bytes"]:
                raise ValueError(f"{method} {family} archive differs from its report")
            reconstructed = decode(artifact, weights)
            expected = test[families == label]
            if not np.array_equal(reconstructed, expected):
                raise ValueError(f"{method} {family} failed independent round-trip")
            verified.append({"method": method, "family": family, "exact_values": int(expected.size),
                             "bytes": artifact.stat().st_size, "sha256": receipt["archive_sha256"]})
    return {"phase": "verified", "archives": verified, "report_sha256": file_sha256(args.archive / "report.json"),
            "data_sha256": data_hash, "disjoint_records": {name: len(items) for name, items in records.items()},
            "free_run_controls": {name: controls(test[families == i]) for i, name in enumerate(tested_families)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("data", "weights", "archive", "output"):
        parser.add_argument(f"--{path}", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    write_json(args.output, audit(args))


if __name__ == "__main__":
    main()
