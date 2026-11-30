"""Test entity renaming and evidence swaps on generated questions."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
from string import ascii_lowercase

from evaluation.provenance import capture
from models.file_hash import file_sha256
from runtime.slot_pointer_reader import SlotPointerReader
from training.train_duplex_text import write_json


TEMPLATES = (
    ("Who wrote {entity}?", "{entity} was written by {answer}."),
    ("Where was {entity} born?", "{entity} was born in {answer}."),
    ("Who founded {entity}?", "{entity} was founded by {answer}."),
    ("Who directed {entity}?", "{entity} was directed by {answer}."),
)


def name(rng):
    return " ".join("Zq" + "".join(rng.choices(ascii_lowercase, k=6)) for _ in range(2))


def example(rng, question, sentence):
    cases = []
    for _ in range(2):
        first, second, answer, foil = (name(rng) for _ in range(4))
        context = sentence.format(entity=second, answer=foil) + " " + sentence.format(entity=first, answer=answer)
        cases.extend(((question.format(entity=first), context, answer),
                      (question.format(entity=second), context, foil)))
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    seed = 123615
    rng = random.Random(seed)
    pointer = SlotPointerReader(args.reader, device=args.device)
    counts = Counter()
    template_counts = {}
    for question, sentence in TEMPLATES:
        local = Counter()
        for _ in range(16):
            cases = [entry for _ in range(8) for entry in example(rng, question, sentence)]
            passages = [[{"id": 1, "text": text, "title": "", "score": -1.}] for _, text, _ in cases]
            predictions = pointer.batch([row[0] for row in cases], passages)
            for first in range(0, len(cases), 4):
                selected = predictions[first:first + 4]
                gold = [row[2] for row in cases[first:first + 4]]
                local.update(pairs=2, exact=sum(item["answer"] == target for item, target in zip(selected, gold, strict=True)))
                for left, right in ((selected[0], selected[2]), (selected[1], selected[3])):
                    left_addresses = [span["offset"] for span in left["evidence"]]
                    right_addresses = [span["offset"] for span in right["evidence"]]
                    local.update(rename_chosen_address_equal=left_addresses[:1] == right_addresses[:1],
                                 rename_all_addresses_equal=left_addresses == right_addresses,
                                 rename_scores_equal=left["margin"] == right["margin"])
                for left, right in ((selected[0], selected[1]), (selected[2], selected[3])):
                    local.update(swapped_anchor_changes_answer=left["answer"] != right["answer"])
        counts.update(local)
        template_counts[question] = local
    write_json(args.output, {"phase": "finished", "seed": seed, "test_only": True,
                             "reader_sha256": file_sha256(args.reader), "reader_steps": pointer.steps,
                             "parameters": pointer.parameters, "counts": counts, "by_template": template_counts,
                             "provenance": capture(("evaluation/slot_pointer_counterfactual.py", "runtime/slot_pointer.py",
                                                     "runtime/slot_pointer_reader.py"))})
    print(json.dumps(counts), flush=True)


if __name__ == "__main__":
    main()
