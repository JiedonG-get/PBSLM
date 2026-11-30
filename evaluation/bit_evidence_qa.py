"""Compare exact positional evidence intersections against the matched span baseline."""

import argparse
import gzip
import json
from pathlib import Path
import resource
from time import perf_counter

import torch

from evaluation.abstract_reader_study import audited_rows, fit, pack, quantize, scores
from evaluation.open_qa_candidate_calibration import candidate_calibration_partition, candidate_features
from evaluation.provenance import capture
from runtime.bit_span_features import evidence_geometry
from runtime.open_qa import benchmark_normalizer, exact_match, normalized
from training.train_duplex_text import write_json


def examples(path, normalize):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            question = row["question"]
            identity = normalized(question)
            if row["split"] == "calibration":
                part = candidate_calibration_partition(identity)
            elif row["split"] == "test":
                if row["overlaps_declared_fit_questions"]:
                    continue
                part = "test"
            else:
                raise ValueError("unexpected evidence partition")
            prediction = row["prediction"]
            spans = [entry for entry in prediction["evidence"] if normalize(entry["answer"])]
            dense = list(candidate_features(row, normalize))
            for span, (features, _) in zip(spans, dense, strict=True):
                text, (start, end) = span["text"], span["offset"]
                if not 0 <= start < end <= len(text) or text[start:end] != span["answer"]:
                    raise ValueError("evidence address fails exact reconstruction")
                features.extend(evidence_geometry(question, text, start, end))
            empty_codes = [()] * len(dense)
            yield part, (identity, dense, empty_codes, empty_codes,
                         exact_match(prediction["answer"], row["aliases"], normalize=normalize), row["retrieval_answer_present"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    began = perf_counter()
    report, audit, path = audited_rows(args.run)
    groups = {"fit": [], "cert": [], "test": []}
    for index, (part, example) in enumerate(examples(path, benchmark_normalizer(report["dataset"])), 1):
        groups[part].append(example)
        if index % 2000 == 0:
            print(json.dumps({"encoded": index}), flush=True)
    partitions = [set(row[0] for row in group) for group in groups.values()]
    if any(not partition for partition in partitions) or len(set.union(*partitions)) != sum(map(len, partitions)):
        raise ValueError("fitting, certification, and test must remain disjoint")
    fitting, cert, test = (pack(rows) for rows in groups.values())
    model, mean, scale = fit(fitting, "baseline", 457532, 16)
    result = scores(fitting, cert, test, model, mean, scale)
    args.output.mkdir(parents=True, exist_ok=False)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    if report["neural_parameters"] + parameters >= 100_000_000:
        raise ValueError("combined system exceeds the parameter limit")
    write_json(args.output / "report.json", {
        "phase": "finished", "dataset": report["dataset"], "prediction_sha256": audit["prediction_sha256"],
        "ranker_parameters": parameters, "total_parameters": report["neural_parameters"] + parameters,
        "feature_names": ["local_anchors", "local_predicates", "clause_anchors", "left_anchor", "right_anchor",
                          "local_negation", "anchor_and_predicate", "span_tokens"],
        "weights": quantize(model, mean, scale, args.output / "ranker.npz"), "float32": result,
        "int8": scores(fitting, cert, test, model, mean, scale), "gpu_bytes": 0,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "seconds": perf_counter() - began,
        "provenance": capture(("evaluation/bit_evidence_qa.py", "runtime/bit_span_features.py", "runtime/bit_evidence.py",
                               "runtime/abstract_reader.py", "evaluation/abstract_reader_study.py")),
    })


if __name__ == "__main__":
    main()
