"""Measure exact streaming of UTF-8 fields beyond the model's fact encoding width."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json, check
from models.file_hash import file_sha256
from runtime.knowledge_lm import generate_field_actions, read_facts
from runtime.knowledge_lm_cli import load_language_model
from runtime.mutable_graph import Edit, MutableGraph


LABELS = (
    "international archives for historical preservation and restoration",
    "新知识档案馆",
    "博物馆公共文化设施与社区教育长期发展中心",
    "global research centre " + "with a distributed collection of scientific instruments " * 8,
)


def audit(graph, model):
    subject = "a public museum"
    predicate = "is located in"
    head, relation = graph.entity_ids((subject, predicate))
    prompt = f"Which entity matches this record: {subject} / {predicate}?\n"
    cases = []
    for index, label in enumerate(LABELS):
        target = graph.entity_id(label)
        event = f"record-{index}"
        graph.apply(event, [Edit(head, relation, target, event, True)])
        snapshot = read_facts(graph, [(head, relation)], focus=(head, relation))
        streamed = []
        answer = generate_field_actions(graph, model, prompt, snapshot,
                                        lambda value, *_: streamed.append(value))
        expected = f"The record shows that {subject} {predicate} {label}."
        check(answer["status"] == "complete" and bytes(streamed).decode() == expected,
              "the complete source label was not reproduced")
        witness = [item for item in answer["evidence"] if item["field"] == 2]
        check(len(witness) == 1 and witness[0]["edge"] == (head, relation, target),
              "the label was copied from the wrong fact")
        start, end = witness[0]["start_byte"], witness[0]["end_byte"]
        check(bytes(streamed[start:end]).decode() == label, "the cited span is incorrect")
        bounded = generate_field_actions(graph, model, prompt, snapshot, lambda *_: None, max_bytes=47)
        check(bounded["status"] == "byte_budget_reached" and bounded["bytes"] <= 47,
              "the delivery budget did not stop output")
        graph.revoke(f"withdraw-{index}", event)
        cases.append({"label_bytes": len(label.encode()), "streamed_bytes": answer["bytes"],
                      "bounded_bytes": bounded["bytes"], "evidence": witness[0]})
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    model, vocabulary = load_language_model(args.checkpoint, args.device)
    check(vocabulary is None, "provide the field action generator")
    with TemporaryDirectory(dir=args.output) as directory, MutableGraph(Path(directory) / "graph.sqlite") as graph:
        cases = audit(graph, model)
    atomic_json(args.output / "report.json", {"phase": "complete", "encoding_bytes_per_field": model.field_width,
                "cases": cases, "checkpoint_sha256": file_sha256(args.checkpoint),
                "provenance": capture(("evaluation/knowledge_lm_long_labels.py", "runtime/knowledge_lm.py"))})


if __name__ == "__main__":
    main()
