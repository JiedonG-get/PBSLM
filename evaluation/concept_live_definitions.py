"""Replay the introduction, withdrawal and restoration of new concept definitions."""

import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json
from models.file_hash import file_sha256
from runtime.concept_memory import register_concept, withdraw_concept_support
from runtime.concept_proposer import ConceptProposer
from runtime.mutable_graph import MutableGraph


FIXTURE = (
    ("zavlin", "a company that lends money and accepts deposits", "the ground next to a river or lake",
     ("The zavlin approved our mortgage .", "The boat stopped at the zavlin .")),
    ("molzet", "a piece of equipment for seeing faraway objects in the sky", "a device that washes dirty clothes",
     ("They used the molzet to look at Jupiter .", "He put his muddy shirts in the molzet .")),
    ("pelnar", "a plant grown for its tall flowering stems", "a voluntary agreement to exchange goods",
     ("The pelnar bloomed in the garden .", "The merchants signed the pelnar .")),
    ("lomvek", "the central storage in a computer that holds active data", "an event that publicly honors a person's life",
     ("The program ran out of lomvek .", "Friends gathered for the lomvek after she died .")),
    ("quelnor", "a person who repairs musical instruments", "a soft fabric worn around the neck",
     ("The violinist took the broken bow to the quelnor .", "She wrapped the quelnor tightly before going outside .")),
    ("tarvil", "a machine that turns sunlight into usable electricity", "a route used by hikers in a forest",
     ("The tarvil charged the batteries during the day .", "We followed the rocky tarvil to the summit .")),
)


def replay(graph, model):
    counts, trace = Counter(), []
    for form, primary, secondary, contexts in FIXTURE:
        key_a, key_b = f"{form}:0", f"{form}:1"
        alias = [("en", form)]
        initial = register_concept(graph, key_a, key_a, alias, source="synthetic-inventory",
                                   definitions=[("en", primary)])["concept"]
        for index, text in enumerate(contexts):
            words = text.split()
            position = words.index(form)
            if index == 0:
                before = model.propose(graph, words, position)
                assert [row["concept"] for row in before["candidates"]] == [initial]
                second = register_concept(graph, key_b, key_b, alias, source="synthetic-inventory",
                                          definitions=[("en", secondary)])["concept"]
            answer = model.propose(graph, words, position)
            expected = (initial, second)[index]
            binding = answer["candidates"]
            assert {item["concept"] for item in binding} == {initial, second}
            assert {tuple(item["definition_evidence"]["sources"]) for item in binding} == {("synthetic-inventory",)}
            counts.update(proposals=1, correct=int(binding[0]["concept"] == expected))
            trace.append({"form": form, "sentence": text, "outcome": answer, "expected": expected})
        token = f"withdraw-{form}"
        withdraw_concept_support(graph, token, second, definitions=[("en", secondary)], source="synthetic-inventory")
        removed = model.propose(graph, words, position)
        assert [row["concept"] for row in removed["candidates"]] == [initial]
        graph.revoke(f"revoke-{form}", token)
        restored = model.propose(graph, words, position)
        assert restored["candidates"] == answer["candidates"]
        counts["definition_withdrawals_and_exact_restores"] += 1
        trace[-1].update(removed=removed, restored=restored)
    return counts, trace


def verify_multiple_definitions(graph, model):
    form = "jelvar"
    description = "a building where money is kept and lent to customers"
    alternative = "a riverbank is a strip of land at the water's edge"
    identity = register_concept(graph, "jelvar", form, [("en", form)], source="manual",
                               definitions=[("en", description), ("en", alternative)])["concept"]
    words = "The jelvar issued a loan to finance our new home .".split()
    first = model.propose(graph, words, 1)
    assert first["scored_definitions"] == 2
    previous = first["candidates"][0]["definition_evidence"]
    with graph.snapshot() as view:
        selected, = view.db.execute("SELECT name FROM entities WHERE id=?", (previous["edge"][-1],)).fetchone()
    removed = description if description in selected else alternative
    withdraw_concept_support(graph, "jelvar-remove", identity, definitions=[("en", removed)], source="manual")
    changed = model.propose(graph, words, 1)
    assert changed["scored_definitions"] == 1
    assert changed["candidates"][0]["definition_evidence"] != previous
    assert changed["candidates"][0]["score"] <= first["candidates"][0]["score"]
    graph.revoke("jelvar-recover", "jelvar-remove")
    restored = model.propose(graph, words, 1)
    assert first["candidates"] == restored["candidates"]
    return {"original": first, "withdrawn": changed, "restored": restored}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--metric", type=Path, required=True)
    parser.add_argument("--gloss", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    model = ConceptProposer(args.encoder, args.metric, args.device, gloss_checkpoint=args.gloss)
    with TemporaryDirectory(dir=args.output) as root, MutableGraph(Path(root) / "probe.sqlite") as graph:
        counts, trace = replay(graph, model)
        trace.append({"multiple_definitions": verify_multiple_definitions(graph, model)})
        counts["multiple_definition_rollbacks"] += 1
    atomic_json(args.output / "traces.json", trace)
    atomic_json(args.output / "report.json", {"phase": "complete", "counts": dict(counts), "fixtures": FIXTURE,
                "traces_sha256": file_sha256(args.output / "traces.json"),
                "gloss_sha256": file_sha256(args.gloss), "metric_sha256": file_sha256(args.metric),
                "provenance": capture(("evaluation/concept_live_definitions.py", "runtime/concept_proposer.py",
                                       "runtime/concept_memory.py"))})


if __name__ == "__main__":
    main()
