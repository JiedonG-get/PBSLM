"""Probe novel phrasing, negation, uncertainty and unsupported relational events."""

import argparse
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import random

import torch

from evaluation.provenance import capture
from models.duplex_lm import file_sha256
from models.narrative_reader import load_narrative_reader
from models.relational_program import RelationalProgram
from training.train_duplex_text import write_json


VARIANTS = {
    "known_syntax_new_names": ("{person} went back to the {destination}.", True),
    "new_verb": ("{person} relocated to the {destination}.", True),
    "reordered": ("In the {destination}, {person} is now located.", True),
    "negated": ("{person} did not move to the {destination}.", False),
    "uncertain": ("Maybe {person} moved to the {destination}.", False),
    "quotation": ("The fictional story says {person} moved to the {destination}.", False),
    "unsupported_relation": ("{person} looks at the {destination}.", False),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worlds", type=int, default=512)
    parser.add_argument("--seed", type=int, default=581671)
    parser.add_argument("--invalidate-unresolved", action="store_true")
    args = parser.parse_args()
    if args.worlds < 1:
        parser.error("a positive independent world count is required")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    reader, _ = load_narrative_reader(args.checkpoint)
    generator = random.Random(args.seed)
    results = []
    records = []
    for variant, (form, should_update) in VARIANTS.items():
        answered = correct = parsed = refused_updates = 0
        for world in range(args.worlds):
            names = ["z" + "".join(generator.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(10)) for _ in range(3)]
            person, original, destination = names
            state = RelationalProgram()
            initial = reader.read([f"{person} moved to the {original}."])[0]
            if initial is not None:
                state.apply(initial, 1)
            statement = form.format(person=person, destination=destination)
            instruction = reader.read([statement])[0]
            parsed += instruction is not None
            if instruction is not None:
                state.apply(instruction, 2)
            else:
                refused_updates += 1
            question = f"Where is {person}?"
            query = reader.read([question])[0]
            value = state.apply(query, 3)[0] if query is not None else None
            if args.invalidate_unresolved and instruction is None:
                value = None
            target = destination if should_update else original
            answered += value is not None
            correct += value == target
            records.append({"variant": variant, "world": world, "initial": names,
                            "statement": statement, "instruction": asdict(instruction) if instruction else None,
                            "question": question, "prediction": value, "target": target})
        results.append({"variant": variant, "worlds": args.worlds, "should_update": should_update,
                        "parsed_updates": parsed, "refused_updates": refused_updates,
                        "answered": answered, "correct": correct, "errors": answered - correct,
                        "coverage": answered / args.worlds,
                        "answered_error_rate": (answered - correct) / answered if answered else None})
    with gzip.open(args.output / "predictions.jsonl.gz", "wt", encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps(row) + "\n")
    report = {"phase": "finished", "checkpoint_sha256": file_sha256(args.checkpoint), "world_seed": args.seed,
              "unresolved_observation_abstention": args.invalidate_unresolved,
              "results": results, "provenance": capture(("evaluation/narrative_generalization.py",
                                                          "models/narrative_reader.py", "models/relational_program.py"))}
    write_json(args.output / "report.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
