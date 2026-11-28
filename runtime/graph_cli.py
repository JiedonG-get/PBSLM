"""Query real graph codes with learned bilingual addressing and explicit unknowns."""

import argparse
import json
from pathlib import Path
import sys

import torch

from models.address_reader import load_reader
from models.duplex_lm import file_sha256
from models.graph_codes import GraphCodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--knowledge", type=Path, required=True)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--threshold", type=float, default=.99)
    membership = parser.add_mutually_exclusive_group()
    membership.add_argument("--exact-membership", action="store_true")
    membership.add_argument("--packed-exact-membership", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 2:
        parser.error("confidence threshold must be between zero and two")
    torch.set_num_threads(2)
    reader, _ = load_reader(args.checkpoint)
    if reader.address_kind != "graph":
        parser.error("a graph-address checkpoint is required")
    threshold = args.threshold
    if args.calibration is not None:
        record = json.loads(args.calibration.read_bytes())
        if record["checkpoint_sha256"] != file_sha256(args.checkpoint):
            parser.error("calibration references a different graph reader")
        threshold = record["threshold"]
    with GraphCodes(args.knowledge, exact_membership=args.exact_membership,
                    packed_exact=args.packed_exact_membership) as memory:
        for line in sys.stdin:
            question = line.strip()
            if question == "/quit":
                break
            if not question:
                continue
            address = reader.read([question])[0]
            answers = memory.answer(address.site, address.region) if address is not None and address.confidence >= threshold else None
            print(json.dumps({"answer": [f"Q{value}" for value in answers] if answers else None,
                              "subject": f"Q{address.site}" if address else None,
                              "relation": f"P{address.region}" if address else None,
                              "confidence": address.confidence if address else 0.,
                              "membership": "packed-exact" if args.packed_exact_membership else
                                            "exact" if args.exact_membership else "fingerprint",
                              "source": memory.manifest["source_url"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
