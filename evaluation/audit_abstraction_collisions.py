"""Count conflicting labels merged by the abstract span encoder on audited questions."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from evaluation.abstract_reader_study import audited_rows
from evaluation.open_qa_candidate_calibration import candidate_calibration_partition
from evaluation.provenance import capture
from runtime.abstract_reader import encode, feature_index
from runtime.open_qa import benchmark_normalizer, exact_match, normalized
from training.train_duplex_text import write_json


def same_shape(question, evidence, aliases, normalize):
    groups = {name: defaultdict(Counter) for name in ("exact_structure", "hashed_4096", "hashed_256")}
    for item in evidence:
        answer = item["answer"]
        if not normalize(answer):
            continue
        text, (first, last) = item["text"], item["offset"]
        if not 0 <= first < last <= len(text) or text[first:last] != answer:
            raise ValueError("answer must reconstruct from its evidence address")
        relation, _ = encode(question, text, answer, first, last, item["title"])
        correct = exact_match(answer, aliases, normalize=normalize)
        signature = tuple(sorted(relation))
        groups["exact_structure"][signature][correct] += 1
        for width in (4096, 256):
            hashed = Counter()
            for key in signature:
                index, sign = feature_index(key, width)
                hashed[index] += sign
            packed = tuple(sorted((index, count) for index, count in hashed.items() if count))
            groups[f"hashed_{width}"][packed][correct] += 1
    return groups


def measure(groups):
    nonzero = len(groups)
    mixed = sum(bins[False] > 0 and bins[True] > 0 for bins in groups.values())
    collision_errors = sum(min(bins[False], bins[True]) for bins in groups.values())
    positives = sum(bins[True] for bins in groups.values())
    clean_positive = any(bins[True] and not bins[False] for bins in groups.values())
    return Counter(buckets=nonzero, mixed_buckets=mixed, questions_with_mixed_buckets=bool(mixed),
                   minority_labels=collision_errors, questions_with_positives=bool(positives),
                   questions_without_clean_positive=bool(positives) and not clean_positive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    started = perf_counter()
    report, audit, path = audited_rows(args.run)
    normalize = benchmark_normalizer(report["dataset"])
    results = defaultdict(lambda: {"exact_structure": Counter(), "hashed_4096": Counter(), "hashed_256": Counter()})
    counts = Counter()
    checksums = {split: sha256() for split in ("fit", "cert", "test")}
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            identity = normalized(row["question"])
            if row["split"] == "calibration":
                split = candidate_calibration_partition(identity)
            elif row["split"] == "test":
                if row["overlaps_declared_fit_questions"]:
                    continue
                split = "test"
            else:
                raise ValueError("unexpected partition in audited source")
            groups = same_shape(row["question"], row["prediction"]["evidence"], row["aliases"], normalize)
            counts[split] += 1
            checksums[split].update((identity + "\n").encode())
            for name, buckets in groups.items():
                results[split][name].update(measure(buckets))
    write_json(args.output, {"phase": "finished", "dataset": report["dataset"], "question_counts": counts,
                             "prediction_sha256": audit["prediction_sha256"], "results": results,
                             "normalized_question_hashes": {split: sha.hexdigest() for split, sha in checksums.items()},
                             "seconds": perf_counter() - started,
                             "provenance": capture(("evaluation/audit_abstraction_collisions.py", "runtime/abstract_reader.py"))})


if __name__ == "__main__":
    main()
