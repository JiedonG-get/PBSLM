"""Measure the impact of distractor count and order on fact-field generation."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
from time import perf_counter_ns

import torch

from evaluation.knowledge_lm_field_actions import generate
from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json, check, quantiles
from models.file_hash import file_sha256
from runtime.knowledge_lm_cli import load_language_model


def evaluate(model, cases, pool, count, device, focus):
    totals = Counter()
    timings = []
    max_cache = 0
    for index, case in enumerate(cases):
        rng = random.Random(927301 + index)
        original = set(case["facts"])
        address = case["subject"], case["predicate"]
        additions = rng.sample([edge for edge in pool if edge not in original and edge[:2] != address], count - 4)
        rows = [*zip(case["facts"], case["active"], strict=True), *((edge, True) for edge in additions)]
        rng.shuffle(rows)
        # Keep the candidates identical and reverse only their ordering.
        answers = []
        for order in (rows, list(reversed(rows))):
            facts, valid = zip(*order, strict=True)
            proposal = {**case, "facts": facts, "active": valid}
            started = perf_counter_ns()
            sentence, ended, witnesses, size = generate(model, proposal, device, focus=focus)
            timings.append(perf_counter_ns() - started)
            answers.append((sentence, ended, tuple((facts[position], field) for position, field in witnesses)))
            max_cache = max(max_cache, size)
        first, second = answers
        exact = first[0] == case["answer"] and first[1]
        totals.update(cases=1, exact=exact, same_output_and_evidence=first == second, unknown=case["absent"],
                      correct_refusals=case["absent"] and exact, unknown_copied_fact=case["absent"] and bool(first[2]))
    return {**totals, "compiled_cache_bytes": max_cache, "latency": quantiles(timings)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--focused", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    cases = json.loads(args.cases.read_bytes())
    for case in cases:
        case["facts"] = tuple(map(tuple, case["facts"]))
    pool = sorted({edge for case in cases for edge in case["facts"]})
    results = {}
    for name, checkpoint in (("base", args.base), ("focused", args.focused)):
        model, vocabulary = load_language_model(checkpoint, args.device)
        check(vocabulary is None, "provide the document field-action models")
        results[name] = {"checkpoint_sha256": file_sha256(checkpoint), "counts": {}}
        for count in (4, 8, 16, 32, 64):
            counts = evaluate(model, cases, pool, count, args.device, name == "focused")
            results[name]["counts"][count] = counts
            print(name, count, counts["exact"], counts["same_output_and_evidence"], flush=True)
    atomic_json(args.output / "report.json", {"phase": "complete", "cases_sha256": file_sha256(args.cases),
                "device": args.device, "results": results,
                "provenance": capture(("evaluation/knowledge_lm_candidate_budget.py",
                                       "evaluation/knowledge_lm_field_actions.py"))})


if __name__ == "__main__":
    main()
