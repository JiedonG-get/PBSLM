"""Test induced relational programs on unseen random entities and longer paths."""

import argparse
from itertools import product
import json
from pathlib import Path
import random

from evaluation.provenance import capture
from models.relation_paths import RelationPaths
from training.train_duplex_text import write_json


def world(rng, relations, nodes=64):
    names = ["entity-" + str(rng.getrandbits(63)) for _ in range(nodes)]
    graph = {}
    for relation in relations:
        for name in names:
            graph[name, relation] = (rng.choice(names),)
    return graph, names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worlds", type=int, default=128)
    parser.add_argument("--seed", type=int, default=196621)
    args = parser.parse_args()
    if args.worlds < 1:
        parser.error("a positive independent world count is required")
    args.output.mkdir(parents=True, exist_ok=False)
    rng = random.Random(args.seed)
    relations = ("owns", "located", "parent", "linked")
    rows = []
    all_predictions = []
    # Each task uses a new underlying composition and newly sampled entities.
    for length in (1, 2, 3):
        for corruption in (0., .02):
            answered = correct = examples_total = unknown_abstained = 0
            code_bytes = []
            exact_program = 0
            for index in range(args.worlds):
                program = tuple(rng.choice(relations) for _ in range(length))
                learner = RelationPaths(relations, maximum_length=3)
                for _ in range(4):
                    graph, names = world(rng, relations)
                    subject = rng.choice(names)
                    target = learner.execute(graph, subject, program)
                    learner.observe(graph, subject, target)
                exact_program += learner.candidates == (program,)
                code_bytes.append(len(learner.checkpoint()))
                graph, names = world(rng, relations)
                for subject in names:
                    target = learner.execute(graph, subject, program)
                    if rng.random() < corruption:
                        target = frozenset((rng.choice(names),))
                    prediction = learner.answer(graph, subject)
                    answered += prediction is not None
                    correct += prediction == target
                    examples_total += 1
                    all_predictions.append({"length": length, "world": index, "exception_probability": corruption,
                                            "subject": subject, "program": program,
                                            "inferred_programs": learner.candidates,
                                            "prediction": sorted(prediction) if prediction else None, "target": sorted(target)})
                unknown_abstained += learner.answer(graph, "absent-entity") is None
            rows.append({"path_length": length, "independent_worlds": args.worlds, "exception_probability": corruption,
                         "training_examples_per_world": 4, "program_identified": exact_program,
                         "test_questions": examples_total, "answered": answered, "correct": correct,
                         "errors": answered - correct, "unknown_abstained": unknown_abstained,
                         "maximum_program_file_bytes": max(code_bytes),
                         "median_program_file_bytes": sorted(code_bytes)[len(code_bytes) // 2]})
    import gzip

    with gzip.open(args.output / "predictions.jsonl.gz", "wt", encoding="utf-8") as stream:
        for row in all_predictions:
            stream.write(json.dumps(row) + "\n")
    report = {"phase": "finished", "seed": args.seed, "results": rows,
              "provenance": capture(("evaluation/relation_path_generalization.py", "models/relation_paths.py"))}
    write_json(args.output / "report.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
