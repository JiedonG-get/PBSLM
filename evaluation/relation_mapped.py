"""Measure compositional relation induction directly over memory-mapped graph codes."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import resource
from time import perf_counter

from evaluation.provenance import capture
from evaluation.relation_abstraction import RELATIONS
from models.duplex_lm import file_sha256
from models.graph_codes import GraphCodes
from models.relation_paths import RelationPaths
from training.train_duplex_text import write_json


def identifier(identity):
    return int(identity[1:])


def cases(args):
    report = json.loads(args.observations.read_bytes())
    path = tuple(identifier(relation) for relation in report["question_target_relation_path"])
    fitting = [(identifier(subject), tuple(map(identifier, answer))) for subject, answer in report["fitting_examples"]]
    fit_subjects = {subject for subject, _ in fitting}
    testing = []
    with gzip.open(args.predictions, "rt", encoding="utf-8") as stream:
        for record in map(json.loads, stream):
            if tuple(map(identifier, record["path"])) == path and identifier(record["subject"]) not in fit_subjects:
                testing.append((identifier(record["subject"]), frozenset(map(identifier, record["target"]))))
    if len(testing) < 500:
        raise ValueError("insufficient matched held-out relation cases")
    return path, fitting, testing, report["source_sha256"]


def check_queries(graph, path, fitting, testing, unknown, incomplete):
    learner = RelationPaths(tuple(map(identifier, RELATIONS)), maximum_length=2)
    for subject, answer in fitting:
        learner.observe(graph, subject, answer)
    counts = Counter()
    timings = []
    for subject, expected in testing:
        start = perf_counter()
        answer = learner.answer(graph, subject)
        timings.append((perf_counter() - start) * 1e6)
        counts.update(known=1, correct=answer == expected, answered=answer is not None)
    for subject in unknown:
        counts.update(unknown=1, unknown_answered=learner.answer(graph, subject) is not None)
    for subject in incomplete:
        counts.update(incomplete_path=1, incomplete_path_answered=learner.answer(graph, subject) is not None)
    timings.sort()
    return {**counts, "program": learner.candidates, "target_program": path,
            "serialized_program_bytes": len(learner.checkpoint()),
            "read_microseconds": {"p50": timings[len(timings) // 2], "p95": timings[int(.95 * (len(timings) - 1))]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--knowledge", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--membership", choices=("exact", "fingerprint", "packed-exact"), required=True)
    parser.add_argument("--packed-knowledge", type=Path)
    args = parser.parse_args()
    packed = args.membership == "packed-exact"
    if packed and args.packed_knowledge is None:
        parser.error("packed-exact measurement requires the packed graph directory")
    path, fitting, testing, graph_hash = cases(args)
    exact = args.membership == "exact"
    directory = args.packed_knowledge if packed else args.knowledge
    with GraphCodes(directory, exact_membership=exact, packed_exact=packed) as graph:
        if graph.manifest["files"]["triples.tsv.gz"]["sha256"] != graph_hash:
            raise ValueError("the online fitting examples refer to a different graph")
        # The source identifier width permits these high IDs, which are verified
        # absent from the sorted exact keys before either membership mode scores.
        with GraphCodes(args.knowledge, exact_membership=True) as oracle:
            maximum_subject = int(oracle.keys[-1]) >> 20
            unknown = range(maximum_subject + 1, min(maximum_subject + 1 + 100000, 1 << 32))
            mask = (1 << 20) - 1
            candidates = oracle.keys[(oracle.keys & mask) == path[0]] >> 20
            incomplete = [int(subject) for subject in candidates
                          if not RelationPaths.execute(oracle, int(subject), path)]
            result = check_queries(graph, path, fitting, testing, unknown, incomplete)
        membership_file = {"exact": "keys.u64", "fingerprint": "index.xor", "packed-exact": "keys.pages"}
        offsets = "offsets.sparse" if packed and "offsets.sparse" in graph.manifest["files"] else "offsets.u32"
        files = [offsets, "tails.u32", membership_file[args.membership], "manifest.json"]
        deployed_bytes = sum((directory / name).stat().st_size for name in files)
    write_json(args.output, {
        "membership": args.membership, "graph_source_sha256": graph_hash, "graph_file_bytes": deployed_bytes,
        "observation_report_sha256": file_sha256(args.observations), "prediction_sha256": file_sha256(args.predictions),
        "neural_parameters": 0, "gpu_bytes": 0,
        "process_peak_rss_bytes_with_exact_oracle": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "results": result, "provenance": capture(("evaluation/relation_mapped.py",
                                                   "models/graph_codes.py", "models/graph_key_pages.py",
                                                   "models/graph_degree_offsets.py", "models/relation_paths.py")),
    })


if __name__ == "__main__":
    main()
