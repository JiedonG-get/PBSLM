"""Evaluate name binding and exact graph answers on preselected natural questions."""

import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import subprocess

from evaluation.coded_risk import risk_upper
from evaluation.open_qa_data import questions
from models.file_hash import file_sha256
from models.graph_codes import GraphCodes
from runtime.graph_questions import answer, open_aliases
from runtime.open_qa import benchmark_normalizer, exact_match


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--knowledge", type=Path, required=True)
    parser.add_argument("--aliases", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--dataset", choices=("nq_open", "trivia_qa"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-alternate-names", action="store_true")
    args = parser.parse_args()
    normalize = benchmark_normalizer(args.dataset)
    sets = {"calibration": Counter(), "test": Counter()}
    with GraphCodes(args.knowledge, packed_exact=True) as graph, closing(open_aliases(args.aliases, graph)) as aliases:
        for row in questions(args.questions, args.dataset):
            prediction, reason = answer(graph, aliases, row["question"],
                                        allow_alternate_names=args.allow_alternate_names)
            sets[row["split"]].update(questions=1, correct=exact_match(prediction, row["aliases"], normalize=normalize))
            sets[row["split"]][reason] += 1
        graph_hash = graph.manifest["files"]["triples.tsv.gz"]["sha256"]
    results = {}
    for name, counts in sets.items():
        answered = counts["answered"]
        correct = counts["correct"]
        results[name] = {**counts, "answered": answered, "errors": answered - correct,
                         "answered_error_upper_95": risk_upper(answered - correct, answered, .05) if answered else None,
                         "coverage": answered / counts["questions"] if counts["questions"] else 0.}
    report = {"phase": "finished", "stage": "development", "dataset": args.dataset,
              "results": results, "neural_parameters": 0, "question_sha256": file_sha256(args.questions),
              "graph_source_sha256": graph_hash, "alias_bank_sha256": file_sha256(args.aliases),
              "alias_bank_bytes": args.aliases.stat().st_size,
              "allow_alternate_names": args.allow_alternate_names,
              "rules_sha256": file_sha256(Path(__file__).resolve().parents[1] / "runtime/graph_questions.py"),
              "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "scope": "predetermined relation templates and canonical Wikidata aliases; adopted for mechanism development only"}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
