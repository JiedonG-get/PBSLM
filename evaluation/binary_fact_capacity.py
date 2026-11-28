"""Test the storage bound when a fixed grammar supplies an address."""

import argparse
import re
from pathlib import Path

import torch

from evaluation.intrinsic_facts import ATTRIBUTES, TEMPLATES, VALUES, world
from evaluation.intrinsic_metrics import fano_bits
from evaluation.provenance import capture
from models.binary_facts import BinaryFacts, answer
from models.duplex_lm import file_sha256
from training.train_duplex_text import write_json


FORM = re.compile(r"R([0-9]+)")
SITE = re.compile(r"[0-9]+")
STORAGE_FORMAT = "pbslm.binary_facts.v1"


def parse(prompt):
    """Fixed input grammar extracts coordinates without reading answer weights."""
    locations = list(FORM.finditer(prompt))
    if len(locations) != 1:
        return -1, -1, -1
    marker = locations[0]
    sites = SITE.findall(prompt[:marker.start()] + prompt[marker.end():])
    properties = [index for index, name in enumerate(ATTRIBUTES) if name in prompt]
    if len(sites) != 1 or len(properties) != 1:
        return -1, -1, -1
    return int(sites[0]), int(marker.group(1)), properties[0]


def measure(packed, probes, size):
    coordinates = []
    targets = []
    valid = []
    for region, site, attr, label, kind in probes:
        if kind not in ("random", "unknown"):
            continue
        for template in TEMPLATES["test"]:
            coordinates.append(parse(template.format(r=region, s=site, a=attr)))
            targets.append(label)
            valid.append(kind == "random")
    site, region, prop = torch.tensor(coordinates).T.contiguous()
    target = torch.tensor(targets)
    values = answer(packed, site, region, prop, size)
    random = torch.tensor(valid)
    answered = values != VALUES
    correct = values == target
    hits = int((correct & random).sum())
    facts = size * 2
    return {
        "test_facts": facts, "test_known_questions": int(random.sum()), "test_known_correct": hits,
        "test_unknown_questions": int((~random).sum()), "test_unknown_false_answers": int((answered & ~random).sum()),
        "answered": int(answered.sum()), "answered_errors": int((answered & ~correct).sum()),
        "estimated_payload_bits": facts * fano_bits(hits / int(random.sum())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sites", type=int, default=512)
    parser.add_argument("--world-seed", type=int, default=1933)
    args = parser.parse_args()
    if args.sites < 32:
        parser.error("use at least 32 addresses")
    data = world(args.world_seed, args.sites)
    training = torch.tensor([(site, region, ATTRIBUTES.index(attr), value)
                             for region, site, attr, value, kind in data["train"] if kind == "random"])
    model = BinaryFacts(args.sites)
    optimizer = torch.optim.SGD(model.parameters(), lr=.5)
    # Every training fact is seen once. The sign of its first gradient stores the bit.
    objective = model.loss(*training.T)
    objective.backward()
    optimizer.step()
    packed = model.pack()
    args.output.mkdir(parents=True)
    checkpoint = args.output / "binary-weights.pt"
    torch.save({"format": STORAGE_FORMAT, "sites": args.sites, "weights": packed}, checkpoint)
    loaded = torch.load(checkpoint, weights_only=True, map_location="cpu")
    report = {
        "format": STORAGE_FORMAT, "world_seed": args.world_seed, "sites": args.sites,
        "payload_bytes": packed.nbytes, "file_bytes": checkpoint.stat().st_size,
        "checkpoint_sha256": file_sha256(checkpoint),
        "scope": "explicit input grammar and learned weights for random facts and region signatures",
        "test": measure(loaded["weights"], data["test"], args.sites),
        "provenance": capture(("evaluation/binary_fact_capacity.py", "models/binary_facts.py",
                               "evaluation/intrinsic_facts.py", "evaluation/intrinsic_metrics.py")),
    }
    write_json(args.output / "report.json", report)
    print(report["test"])


if __name__ == "__main__":
    main()
