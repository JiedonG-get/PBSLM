"""Audit fixed confidence cutoffs for genuine and unsupported document paths."""

import argparse
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from evaluation.coded_risk import risk_upper
from evaluation.graph_relation_contextual import score
from evaluation.graph_relation_documents import assess_chains, load_splits, measure_edges
from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json
from models.file_hash import file_sha256
from models.graph_relation_encoder import ContextRelationModel


def summary(rows):
    answered = [row for row in rows if row["prediction"] is not None]
    errors = sum(row["prediction"] != row["expected"] for row in answered)
    return {"documents": len(rows), "answered": len(answered), "errors": errors,
            "coverage": len(answered) / max(1, len(rows)),
            "upper_95": risk_upper(errors, len(answered), .05)}


def score_thresholds(root, model, documents, scored, thresholds, seed):
    outcomes = {}
    for threshold in thresholds:
        with TemporaryDirectory(dir=root) as work:
            metrics, audits = assess_chains(Path(work), scored, documents, model.relations, threshold, seed)
        outcomes[str(threshold)] = {"directed_edges": measure_edges(scored, threshold),
                                    "paired_paths": metrics,
                                    "annotated_paths": summary([row for row in audits if row["expected"] is not None]),
                                    "unsupported_controls": summary([row for row in audits if row["expected"] is None]),
                                    "audits": audits}
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--baseline-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    baseline = json.loads(args.baseline_report.read_bytes())
    seed = baseline["seed"]
    partitions = load_splits(args.data, baseline["document_counts"], seed)
    args.output.mkdir(parents=True, exist_ok=False)
    ids = args.output / "partitions.json"
    atomic_json(ids, {name: [index for index, _ in selected] for name, selected in partitions.items()})
    if file_sha256(ids) != baseline["partitions_sha256"]:
        raise ValueError("document partition has changed")
    proposer, threshold = ContextRelationModel.load(args.checkpoint, args.encoder, args.device)
    cutoffs = (threshold, .35, .5, .65, .8, .9, .95, .98, .99, .995, .999)
    output = {}
    traces = {}
    for split in ("dev", "test"):
        documents = partitions[split]
        scored, _ = score(proposer.encoder, proposer.classifier, documents)
        output[split] = score_thresholds(args.output, proposer.classifier, documents, scored, cutoffs, seed)
        traces[split] = {cutoff: record.pop("audits") for cutoff, record in output[split].items()}
        print(split, [(cut, row["paired_paths"]["answered"], row["paired_paths"]["false_answers"])
                      for cut, row in output[split].items()], flush=True)
    with gzip.GzipFile(filename=str(args.output / "traces.json.gz"), mode="wb", mtime=0) as stream:
        stream.write(json.dumps(traces, separators=(",", ":")).encode())
    atomic_json(args.output / "report.json", {"phase": "complete", "cutoffs": cutoffs,
                "baseline_partition_sha256": file_sha256(ids), "checkpoint_sha256": file_sha256(args.checkpoint),
                "results": output, "provenance": capture(("evaluation/graph_association_risk.py",
                                                          "evaluation/graph_relation_documents.py"))})


if __name__ == "__main__":
    main()
