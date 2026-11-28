"""Evaluate learned text instructions, unseen names and grounded relational answers."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import random
import re

import torch

from evaluation.coded_risk import risk_upper, score
from evaluation.narrative_data import annotate, dataset_sha256, stories
from evaluation.provenance import capture
from models.duplex_lm import file_sha256
from models.narrative_reader import Instruction, load_narrative_reader
from models.relational_program import RelationalProgram
from training.train_duplex_text import write_json


THINGS = ("mary", "sandra", "daniel", "john", "milk", "apple", "football",
          "bathroom", "kitchen", "bedroom", "hallway", "garden", "office")


def rename(story, seed):
    rng = random.Random(seed)
    aliases = {name: "z" + "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(11)) for name in THINGS}

    def replace_word(match):
        word = match.group()
        new = aliases.get(word.lower(), word)
        return new.capitalize() if word[:1].isupper() else new

    return [{**row, "text": re.sub(r"[A-Za-z]+", replace_word, row["text"]),
             "answer": aliases.get(row["answer"], row["answer"])} for row in story]


def execute(story, instructions, *, threshold, task, identity):
    state = RelationalProgram()
    records = []
    failed_parse = False
    false_emissions = 0
    instruction_correct = 0
    for row, instruction in zip(story, instructions, strict=True):
        expected = annotate(row["text"])
        if instruction is not None:
            instruction_correct += (instruction.operation, instruction.subject, instruction.value) == (
                expected.operation, expected.subject.lower(), expected.value.lower() if expected.value else None,
            )
        prediction, evidence = None, ()
        if instruction is None or instruction.confidence < threshold:
            failed_parse = True
        else:
            prediction, evidence = state.apply(instruction, row["index"])
            false_emissions += prediction is not None and row["answer"] is None
        if row["answer"] is not None:
            prediction = None if failed_parse else prediction
            records.append({"task": task, "story": identity, "line": row["index"], "question": row["text"],
                            "prediction": prediction, "target": row["answer"], "confidence": 1. if prediction else 0.,
                            "evidence": list(evidence), "reference_support": row["support"],
                            "all_reference_support_in_evidence": set(row["support"]) <= set(evidence),
                            "prior_parse_failure": failed_parse})
    return records, {"sentences": len(story), "instruction_correct": instruction_correct,
                     "false_emissions": false_emissions,
                     "state_json_bytes": len(json.dumps(state.snapshot(), separators=(",", ":")).encode())}


def interpreted(reader, dataset):
    result = []
    for story in dataset:
        result.append(reader.read([row["text"] for row in story]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--calibration-unit", choices=("question", "story"), default="story")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    reader, checkpoint = load_narrative_reader(args.checkpoint)
    provenance = capture(("evaluation/eval_narrative_program.py", "evaluation/narrative_data.py",
                          "models/narrative_reader.py", "models/relational_program.py"))
    formal = []
    for task in (1, 2, 3):
        training = stories(args.data, "train", task=task)
        validation = [story for index, story in enumerate(training)
                      if int.from_bytes(sha256(f"{task}:{index}".encode()).digest()[:4], "little") % 10 >= 6]
        validation_instructions = interpreted(reader, validation)
        candidates = []
        for threshold in (0., .5, .8, .9, .95, .99, .995, .999):
            rows = []
            answered_stories = 0
            erroneous_stories = 0
            for index, (story, instructions) in enumerate(zip(validation, validation_instructions, strict=True)):
                records, _ = execute(story, instructions, threshold=threshold, task=task, identity=index)
                rows.extend(records)
                answered = [record for record in records if record["prediction"] is not None]
                answered_stories += bool(answered)
                erroneous_stories += any(record["prediction"] != record["target"] for record in answered)
            candidates.append({"threshold": threshold, **score(rows, 0.), "answered_stories": answered_stories,
                               "erroneous_stories": erroneous_stories})
        # Control selection errors across the same fixed set of full-pipeline thresholds.
        for candidate in candidates:
            errors = candidate["erroneous_stories"] if args.calibration_unit == "story" else candidate["errors"]
            answered = candidate["answered_stories"] if args.calibration_unit == "story" else candidate["answered"]
            candidate["risk_upper"] = risk_upper(errors, answered, .05 / len(candidates))
        passing = [candidate for candidate in candidates if candidate["risk_upper"] <= .01]
        threshold = max(passing, key=lambda item: item["answered"])["threshold"] if passing else 2.
        testing = stories(args.data, "test", task=task)
        for variant in ("original", "renamed"):
            dataset = testing if variant == "original" else [rename(story, 93091 + index) for index, story in enumerate(testing)]
            predictions = interpreted(reader, dataset)
            all_rows = []
            summary = {"sentences": 0, "instruction_correct": 0, "false_emissions": 0, "peak_state_json_bytes": 0}
            oracle = []
            unknown_false_answers = 0
            for index, (story, instructions) in enumerate(zip(dataset, predictions, strict=True)):
                records, counts = execute(story, instructions, threshold=threshold, task=task, identity=index)
                all_rows.extend(records)
                for key in ("sentences", "instruction_correct", "false_emissions"):
                    summary[key] += counts[key]
                summary["peak_state_json_bytes"] = max(summary["peak_state_json_bytes"], counts["state_json_bytes"])
                labelled = [annotate(row["text"]) for row in story]
                oracle_instructions = [Instruction(item.operation, item.subject.lower(), item.value.lower() if item.value else None, 1.)
                                       for item in labelled]
                oracle_records, _ = execute(story, oracle_instructions, threshold=0., task=task, identity=index)
                oracle.extend(oracle_records)
                # A name absent from the story must be rejected by the state program.
                unknown = "unknownentity" + "z" * (index % 17)
                unknown_prediction = reader.read([f"Where is {unknown}?"])[0]
                if unknown_prediction is not None:
                    state = RelationalProgram()
                    for row, instruction in zip(story, instructions, strict=True):
                        if instruction is not None and instruction.confidence >= threshold:
                            state.apply(instruction, row["index"])
                    value, _ = state.apply(unknown_prediction, max(row["index"] for row in story) + 1)
                    unknown_false_answers += value is not None
            path = args.output / f"task-{task}-{variant}.jsonl.gz"
            with gzip.open(path, "wt", encoding="utf-8") as stream:
                for row in all_rows:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            result = {"task": task, "variant": variant, "stories": len(dataset), "threshold": threshold,
                      "test": score(all_rows, 0.), "oracle_instructions": score(oracle, 0.),
                      "unknown_questions": len(dataset), "unknown_false_answers": unknown_false_answers,
                      "diagnostics": summary, "calibration_candidates": candidates,
                      "prediction_sha256": file_sha256(path)}
            formal.append(result)
            write_json(args.output / "progress.json", {"phase": "running", "results": formal})
            print(json.dumps(result), flush=True)
    report = {"phase": "finished", "checkpoint_sha256": file_sha256(args.checkpoint),
              "checkpoint_bytes": args.checkpoint.stat().st_size, "source_sha256": dataset_sha256(args.data),
              "selected_training_step": checkpoint["step"], "results": formal, "provenance": provenance,
              "calibration_unit": args.calibration_unit,
              "calibration_stories_independent_of_model_selection": bool(checkpoint["settings"].get("partition_rule")),
              "risk_target": "any erroneous answer in an accepted independent story" if args.calibration_unit == "story"
                             else "answer-level error, within-story independence is unverified"}
    write_json(args.output / "report.json", report)


if __name__ == "__main__":
    main()
