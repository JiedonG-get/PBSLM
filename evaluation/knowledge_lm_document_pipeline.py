"""Measure how automatic tuple scoring affects live sentence generation."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from evaluation.graph_relation_contextual import score as relation_score
from evaluation.graph_relation_documents import load_splits
from evaluation.provenance import capture
from evaluation.train_document_knowledge_lm import PREDICATES, canonical
from evaluation.verify_mutable_graph import atomic_json
from models.file_hash import file_sha256
from models.graph_relation_encoder import ContextRelationModel
from runtime.knowledge_lm import generate_field_actions, read_facts
from runtime.knowledge_lm_cli import load_language_model
from runtime.mutable_graph import Edit, MutableGraph


CUTOFFS = (.2, .5, .8, .9, .95)


def observations(document, scored, calibration):
    names = [canonical(mentions) for mentions in document["vertexSet"]]
    gold, predictions = defaultdict(set), {}
    for label in document["labels"]:
        relation = int(label["r"][1:])
        if relation in PREDICATES:
            edge = names[label["h"]], PREDICATES[relation], names[label["t"]]
            gold[edge].update(label["evidence"])
    for (head, relation, tail), (confidence, sentence) in scored.items():
        subject, target = names[head - 1], names[tail - 1]
        if not subject or not target or subject == target or relation not in PREDICATES:
            continue
        edge = subject, PREDICATES[relation], target
        value = max(1e-6, min(1 - 1e-6, confidence))
        adjusted = 1 / (1 + math.exp(-(calibration["gain"] * math.log(value / (1 - value)) + calibration["bias"])))
        if edge not in predictions or adjusted > predictions[edge][0]:
            predictions[edge] = adjusted, sentence
    return predictions, gold


def render(model, graph, case, predictions, gold, cutoff):
    focus = case["subject"], case["predicate"]
    desired = (*focus, case["target"])
    retained = {tuple(edge) for edge in case["facts"]}
    selected = {edge: record for edge, record in predictions.items()
                if (edge[:2] == focus or edge in retained) and record[0] >= cutoff
                and not (case["absent"] and edge == desired)}
    focused = [edge for edge in selected if edge[:2] == focus]
    info = {"document": case["document"], "has_target": desired in selected, "unknown": case["absent"],
            "address_candidates": len(focused), "candidates": len(selected)}
    if len(focused) != 1:
        return {**info, "status": "deferred", "sentence": None, "correct": False, "grounded": False}
    forms = dict.fromkeys(word for edge in selected for word in edge)
    tags = dict(zip(forms, graph.entity_ids(forms), strict=True))
    fields = {tuple(tags[word] for word in edge): (edge, probability, sentence)
              for edge, (probability, sentence) in selected.items()}
    graph.apply("proposed", [Edit(*edge, f"document-{case['document']}:{sentence}", True)
                             for edge, (_, _, sentence) in fields.items()])
    snapshot = read_facts(graph, [edge[:2] for edge in fields],
                          scores={edge: score for edge, (_, score, _) in fields.items()},
                          focus=tuple(tags[word] for word in focus))
    prompt = f"Which entity matches this record: {focus[0]} / {focus[1]}?\n"
    answer = generate_field_actions(graph, model, prompt, snapshot, lambda *_: None)
    proof = []
    for citation in answer.get("evidence", ()):
        edge, _, sentence = fields[citation["edge"]]
        proof.append({"fields": edge, "sentence": sentence, "supported": sentence in gold.get(edge, ())})
    correct = not case["absent"] and answer["text"] == case["answer"]
    grounded = correct and len(proof) == 3 and all(item["supported"] and item["fields"] == desired for item in proof)
    return {**info, "status": answer["status"], "sentence": answer["text"], "proof": proof,
            "correct": correct, "grounded": grounded}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "baseline", "encoder", "relation", "calibration", "generator", "cases", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    baseline = json.loads(args.baseline.read_bytes())
    corpus = dict(load_splits(args.data, baseline["document_counts"], baseline["seed"])["test"])
    cases = json.loads(args.cases.read_bytes())
    receipt = json.loads(args.calibration.read_bytes())["documents"]
    if file_sha256(args.relation) != receipt["score_checkpoint_sha256"]:
        raise ValueError("the calibrator requires its original relation classifier")
    scorer, _ = ContextRelationModel.load(args.relation, args.encoder, args.device)
    docs = {case["document"]: corpus[case["document"]] for case in cases}
    scored, _ = relation_score(scorer.encoder, scorer.classifier, list(docs.items()))
    known = {index: observations(docs[index], predictions, receipt["calibration"])
             for index, (_, predictions) in zip(docs, scored, strict=True)}
    model, vocab = load_language_model(args.generator, args.device)
    if vocab is not None:
        raise ValueError("provide a field-action generator")
    reports, traces = {}, {}
    for cutoff in CUTOFFS:
        rows = []
        counts = Counter()
        for case in cases:
            estimates, evidence = known[case["document"]]
            with TemporaryDirectory(dir=args.output) as folder, MutableGraph(Path(folder) / "case.sqlite") as graph:
                row = render(model, graph, case, estimates, evidence, cutoff)
            rows.append(row)
            answered = row["status"] == "complete" and bool(row.get("proof"))
            counts.update(cases=1, unknown=row["unknown"], answered=answered, correct=row["correct"],
                          wrong=answered and not row["correct"], grounded=row["grounded"],
                          candidate_matches=row["has_target"], unknown_answered=answered and row["unknown"],
                          correct_refusals=row["unknown"] and not answered)
        reports[str(cutoff)], traces[str(cutoff)] = dict(counts), rows
        print(cutoff, dict(counts), flush=True)
    predictions = args.output / "predictions.json.gz"
    with gzip.GzipFile(filename=str(predictions), mode="wb", mtime=0) as archive:
        archive.write(json.dumps(traces, separators=(",", ":")).encode())
    atomic_json(args.output / "report.json", {"phase": "complete", "cutoffs": reports,
                "scope": "structured query, frozen distractor addresses, gold-target withdrawal for absence controls",
                "frozen_case_sha256": file_sha256(args.cases), "calibrator_sha256": file_sha256(args.calibration),
                "generator_sha256": file_sha256(args.generator), "prediction_sha256": file_sha256(predictions),
                "provenance": capture(("evaluation/knowledge_lm_document_pipeline.py", "runtime/knowledge_lm.py"))})


if __name__ == "__main__":
    main()
