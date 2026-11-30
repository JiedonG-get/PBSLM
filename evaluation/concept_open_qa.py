"""Compare concept-qualified corroboration on frozen open-QA answer candidates."""

import argparse
from collections import Counter, defaultdict
import gzip
from itertools import combinations
import json
from pathlib import Path
import resource
from time import perf_counter_ns

import numpy as np

from evaluation.concept_inventory import FILES, wordnet
from evaluation.open_qa_candidate_calibration import candidate_calibration_partition, candidate_features, predict
from evaluation.open_qa_evidence_calibration import fit, study
from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json
from models.file_hash import file_sha256
from runtime.concept_memory import features
from runtime.open_qa import benchmark_normalizer, exact_match, normalized


PARTS = ("fit", "cert", "test")


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def source_receipt(run):
    report = json.loads((run / "report.json").read_bytes())
    audit = json.loads((run / "independent-audit.json").read_bytes())
    predictions = run / "predictions.jsonl.gz"
    if (not audit["verified"] or not audit["partition_integrity"]
            or audit["report_sha256"] != file_sha256(run / "report.json")
            or audit["prediction_sha256"] != file_sha256(predictions)):
        raise ValueError("frozen candidate source differs from its audit")
    return report, predictions, audit["prediction_sha256"]


def concept_features(candidates, normalize, inventory, glosses, counts):
    by_surface = defaultdict(set)
    by_concept = defaultdict(set)
    assignments = []
    for candidate in candidates:
        answer = normalize(candidate["answer"])
        title = normalized(candidate["title"])
        by_surface[answer].add(title)
        offset_a, offset_b = candidate["offset"]
        text = candidate["text"]
        context = features(text[max(0, offset_a - 96):min(len(text), offset_b + 96)], answer)
        senses = {entry[2] for entry in inventory.get((answer.replace(" ", "_"), "n"), ())}
        rankings = []
        for sense in senses:
            terms = glosses[sense]
            common = len(context & terms)
            if common >= 2:
                rankings.append((common / min(len(context), len(terms)), sense))
        rankings.sort(reverse=True)
        assignment = rankings[0][1] if rankings and rankings[0][0] >= .20 and (
            len(rankings) == 1 or rankings[0][0] - rankings[1][0] >= .15) else None
        if assignment is not None:
            by_concept[assignment].add(title)
        assignments.append((answer, title, assignment))
        counts.update(spans=1, dictionary_candidates=bool(senses), ambiguous_dictionary_candidates=len(senses) > 1,
                      context_assignments=assignment is not None)
    return [(float(sense is not None), len(by_concept[sense]) if sense is not None else 0,
             len(by_surface[answer]) - len(by_concept[sense] & by_surface[answer]) if sense is not None else 0)
            for answer, _, sense in assignments]


def form_groups(predictions, normalizer, inventory, glosses):
    groups = {kind: {part: [] for part in PARTS} for kind in ("surface", "concept")}
    records = {part: set() for part in PARTS}
    coverage = Counter()
    for row in read_rows(predictions):
        identity = normalized(row["question"])
        if row["split"] == "calibration":
            part = candidate_calibration_partition(identity)
        elif row["split"] == "test" and not row["overlaps_declared_fit_questions"]:
            part = "test"
        else:
            continue
        records[part].add(identity)
        original = row["prediction"]
        candidates = original["evidence"]
        extra = concept_features(candidates, normalizer, inventory, glosses, coverage)
        selected_extra = [feature for candidate, feature in zip(candidates, extra, strict=True)
                          if normalizer(candidate["answer"]).split()]
        raw = list(candidate_features(row, normalizer))
        augmented = [([*values, *more], label) for (values, label), more in zip(raw, selected_extra, strict=True)]
        previous = exact_match(original["answer"], row["aliases"], normalize=normalizer), original["answer"] is not None
        groups["surface"][part].append((raw, *previous))
        groups["concept"][part].append((augmented, *previous))
    if any(records[left] & records[right] for left, right in combinations(PARTS, 2)):
        raise ValueError("fitting, certification and held-out partitions overlap")
    return groups, dict(coverage)


def select(group):
    pairs = [row for candidates, _, _ in group["fit"] for row in candidates]
    matrix, labels = zip(*pairs, strict=True)
    mean, scale, weights = fit(np.asarray(matrix), np.asarray(labels))

    def scores(values):
        return weights[0] + ((values - mean) / scale) @ weights[1:]

    fitted, _, fit_eligible, _ = predict(group["fit"], scores)
    cert, cert_correct, cert_eligible, _ = predict(group["cert"], scores)
    test, test_correct, test_eligible, counts = predict(group["test"], scores)
    return {"parameters": len(weights), "heldout_counts": dict(counts),
            "heldout_exact_match": counts["selected_correct"] / counts["questions"],
            "selection": study(fitted[fit_eligible], cert, test, (cert_correct, cert_eligible), (test_correct, test_eligible))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--wordnet", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if file_sha256(args.wordnet) != FILES["wordnet-3.0.tar.gz"]:
        raise ValueError("WordNet input differs from the pinned archive")
    args.output.mkdir(parents=True, exist_ok=False)
    results = {}
    for run in args.runs:
        report, predictions, digest = source_receipt(run)
        normalize = benchmark_normalizer(report["dataset"])
        requested = {(normalize(candidate["answer"]).replace(" ", "_"), "n") for row in read_rows(predictions)
                     for candidate in row["prediction"]["evidence"]}
        inv, _, senses = wordnet(args.wordnet, requested)
        glosses = {sense: features(gloss, "") for sense, (_, gloss) in senses.items()}
        started = perf_counter_ns()
        groups, coverage = form_groups(predictions, normalize, inv, glosses)
        elapsed = (perf_counter_ns() - started) / 1e9
        tested = {kind: select(data) for kind, data in groups.items()}
        totals = [report["neural_parameters"] + method["parameters"] for method in tested.values()]
        if max(totals) >= 100_000_000:
            raise ValueError("deployment parameters exceed the study ceiling")
        results[report["dataset"]] = {"reader_parameters": report["neural_parameters"], "total_parameters": totals,
                                      "candidate_prediction_sha256": digest, "concept_use": coverage,
                                      "compiled_senses": len(senses), "feature_construction_seconds": elapsed,
                                      "candidate_reranking": tested}
        print(report["dataset"], {name: row["heldout_exact_match"] for name, row in tested.items()}, flush=True)
    atomic_json(args.output / "report.json", {"phase": "complete", "dictionary_sha256": FILES["wordnet-3.0.tar.gz"],
                "dictionary_archive_bytes": args.wordnet.stat().st_size, "results": results,
                "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                "provenance": capture(("evaluation/concept_open_qa.py", "evaluation/open_qa_candidate_calibration.py",
                                       "evaluation/concept_inventory.py"))})


if __name__ == "__main__":
    main()
