"""Audit learned addresses, exact knowledge codes, abstention and stable growth."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
import re
import resource
from time import perf_counter

import numpy as np
import torch

from evaluation.coded_queries import ATTRIBUTES, make_query, save_queries
from evaluation.coded_risk import calibrate, score
from evaluation.provenance import capture
from models.address_reader import load_reader
from models.duplex_lm import file_sha256
from models.program_memory import PAGE_SIZE, ProgramMemory, write_memory
from training.train_duplex_text import write_json


SOURCES = ("evaluation/eval_coded_memory.py", "evaluation/coded_queries.py", "evaluation/coded_risk.py",
           "models/address_reader.py", "models/program_memory.py")


def stable_world(seed, sites):
    generators = [np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(5)]
    pages = (sites + PAGE_SIZE - 1) // PAGE_SIZE
    coefficients = generators[0].integers(0, 16, (pages, 2, 2), dtype=np.uint16)
    rows = np.arange(sites)
    parameters = coefficients[rows // PAGE_SIZE]
    values = ((parameters[:, :, 0] * (rows[:, None] % PAGE_SIZE) + parameters[:, :, 1]) % 16).astype(np.uint8)
    mask = generators[1].random((sites, 2)) < .02
    replacement = generators[2].integers(0, 16, (sites, 2), dtype=np.uint8)
    values[mask] = replacement[mask]
    regions = generators[3].integers(0, 16, sites, dtype=np.uint8)
    valid = generators[4].random((sites, 2)) >= .1
    return values, regions, valid


def pool(seed, sites, regions, *, split, count):
    rng = random.Random(seed)
    result = []
    for _ in range(count):
        mode = rng.random()
        row = rng.randrange(sites)
        region = int(regions[row])
        if mode < .15:
            region = (region + rng.randrange(1, 16)) % 16
        elif mode < .3:
            row += sites
        attribute = 2 if .3 <= mode < .4 else None
        result.append(make_query(rng, split, site=row, region=region, attribute=attribute,
                                 negative=.4 <= mode < .5))
    return result


def exact_parse(text):
    identities = re.findall(r"S[0-9]{3,8}", text)
    regions = re.findall(r"R[0-9]{2}", text)
    attributes = [axis for axis, words in enumerate(ATTRIBUTES) if any(word in text for word in words)]
    if len(identities) != 1 or len(regions) != 1 or len(attributes) != 1:
        return None
    return int(identities[0][1:]), int(regions[0][1:]), attributes[0]


@torch.inference_mode()
def predict(reader, memory, examples, *, batch):
    rows = []
    began = perf_counter()
    for begin in range(0, len(examples), batch):
        part = examples[begin:begin + batch]
        addresses = reader.read([item.text for item in part])
        for query, address in zip(part, addresses, strict=True):
            target = memory.answer(*query.address) if query.address is not None else None
            prediction = memory.answer(*address.key) if address is not None else None
            fixed = exact_parse(query.text)
            rows.append({"query": asdict(query), "address": address.key if address else None,
                         "address_correct": (address.key if address else None) == query.address,
                         "confidence": address.confidence if address else 0.,
                         "prediction": prediction, "target": target,
                         "grammar_prediction": memory.answer(*fixed) if fixed is not None else None})
    return rows, perf_counter() - began


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sizes", nargs="+", type=int, default=(512, 8192, 65536, 1048576))
    parser.add_argument("--seed", type=int, default=56189)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--calibration", type=int, default=8192)
    parser.add_argument("--questions", type=int, default=8192)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--training-report", type=Path)
    parser.add_argument("--checkpoint-selection", choices=("best", "latest"), default="best")
    args = parser.parse_args()
    if min(*args.sizes, args.batch, args.calibration, args.questions) < 1:
        parser.error("positive memory sizes and evaluation counts are required")
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    reader, checkpoint = load_reader(args.checkpoint, args.device)
    stage = "development" if args.development else "held_out"
    if not args.development:
        training_report = args.training_report or args.checkpoint.parent / "report.json"
        report = json.loads(training_report.read_bytes())
        if report["phase"] != "finished" or report["effective_seconds"] < 36000:
            raise ValueError("formal evaluation requires the completed ten-hour run")
        if report[f"{args.checkpoint_selection}_sha256"] != file_sha256(args.checkpoint):
            raise ValueError("formal reader differs from the declared training checkpoint")
    largest = max(args.sizes)
    values, regions, valid = stable_world(args.seed, largest)
    reports = []
    anchors = None
    previous_answers = None
    previous_size = 0
    for size in sorted(args.sizes):
        path = args.output / f"knowledge-{size}.cdm"
        write_memory(path, values[:size], regions[:size], valid[:size], page_codec="adaptive")
        with ProgramMemory(path) as memory:
            split = "validation" if args.development else "evaluation"
            calibration = pool(503211, size, regions, split=split, count=args.calibration)
            test = pool(947681, size, regions, split=split, count=args.questions)
            challenge_split = "challenge" if args.development else "challenge_holdout"
            challenged = pool(837221, size, regions, split=challenge_split, count=args.questions)
            save_queries(args.output / f"calibration-{size}.jsonl", calibration)
            save_queries(args.output / f"test-{size}.jsonl", test)
            calibration_rows, calibration_seconds = predict(reader, memory, calibration, batch=args.batch)
            threshold = calibrate(calibration_rows)
            rows, test_seconds = predict(reader, memory, test, batch=args.batch)
            challenge_rows, challenge_seconds = predict(reader, memory, challenged, batch=args.batch)
            if anchors is None:
                anchor_candidates = pool(770911, size, regions, split=split, count=4096)
                anchors = [query for query in anchor_candidates if query.address is not None
                           and memory.answer(*query.address) is not None]
            anchor_rows, _ = predict(reader, memory, anchors, batch=args.batch)
            answers = [row["prediction"] for row in anchor_rows]
            retained = sum(a == b for a, b in zip(answers, previous_answers, strict=True)) if previous_answers else None
            new_known = sum(row["target"] is not None and row["query"]["site"] >= previous_size for row in rows)
            grammar = [{**row, "prediction": row["grammar_prediction"], "confidence": 1.} for row in rows]
            result = {"sites": size, "known_facts": int(valid[:size].sum()), "knowledge_bytes": path.stat().st_size,
                      "knowledge_sha256": file_sha256(path), "allocated_index_and_page_bytes": memory.allocated_bytes,
                      "calibration": threshold, "test": score(rows, threshold["threshold"]),
                      "challenge": score(challenge_rows, threshold["threshold"]), "fixed_grammar": score(grammar, 0.),
                      "address_correct": sum(row["address_correct"] for row in rows),
                      "anchor_answers_equal_to_previous": retained, "anchor_questions": len(anchors),
                      "new_known_test_opportunities": new_known,
                      "seconds": {"calibration": calibration_seconds, "test": test_seconds, "challenge": challenge_seconds}}
            with (args.output / f"predictions-{size}.jsonl").open("x", encoding="utf-8") as stream:
                for split_name, predictions in (("calibration", calibration_rows), ("test", rows), ("challenge", challenge_rows)):
                    for row in predictions:
                        stream.write(json.dumps({"split": split_name, **row}, ensure_ascii=False) + "\n")
            previous_answers, previous_size = answers, size
            reports.append(result)
            write_json(args.output / "progress.json", {"stage": stage, "results": reports})
            print(json.dumps(result, allow_nan=False), flush=True)
    report = {"phase": "finished", "stage": stage, "checkpoint_sha256": file_sha256(args.checkpoint),
              "checkpoint_selection": args.checkpoint_selection,
              "reader_bytes": args.checkpoint.stat().st_size, "reader_parameters": sum(p.numel() for p in reader.parameters()),
              "reader_step": checkpoint["step"], "reader_selected_at_seconds": checkpoint["effective_seconds"],
              "seed": args.seed, "results": reports,
              "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
              "peak_cuda_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else 0,
              "provenance": capture(SOURCES)}
    write_json(args.output / "report.json", report)


if __name__ == "__main__":
    main()
