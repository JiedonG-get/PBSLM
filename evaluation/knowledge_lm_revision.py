"""Audit knowledge-only text prediction changes over real graph transactions."""

import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import torch

from evaluation.knowledge_lm_data import END, RELATIONS, VOCAB, encode_field, encode_words, fact_prefix, names
from evaluation.provenance import capture
from evaluation.train_knowledge_lm import decoded, generate
from evaluation.verify_mutable_graph import atomic_json, quantiles
from models.file_hash import file_sha256
from runtime.concept_memory import register_concept
from runtime.knowledge_lm import KnowledgeCache, KnowledgeDecoder, read_facts
from runtime.knowledge_lm_cli import load_language_model
from runtime.mutable_graph import Edit, MutableGraph


def materialize(graph, record, tag):
    relation_ids = {name: index for index, name in enumerate(RELATIONS, 1)}
    all_names = sorted({value for subject, _, target, _ in record["facts"] for value in (subject, target)})
    ids = {name: register_concept(graph, f"{tag}:{name}", f"{tag}:{name}", (), source="fixture")["concept"]
           for name in all_names}
    labels = {value: name for name, value in (*relation_ids.items(), *ids.items())}
    edges = {tuple((ids[subject], relation_ids[relation], ids[target])): confidence
             for subject, relation, target, confidence in record["facts"]}
    graph.apply(f"write-{tag}", [Edit(*edge, tag, True) for edge in edges])
    addresses = [(ids[subject], relation_ids[relation]) for subject, relation, _, _ in record["facts"]]
    return ids, labels, edges, addresses


def read(graph, fixture):
    _, labels, scores, addresses = fixture
    return read_facts(graph, addresses, max_facts=6, field_name=lambda _, identity: labels[identity], scores=scores)


@torch.inference_mode()
def start(cache, question, snapshot):
    decoder = KnowledgeDecoder(cache)
    decoder.push(encode_words(question))
    if snapshot is not None:
        decoder.refresh(snapshot)
    return decoder


def stream(decoder, limit=20):
    items = []
    for _ in range(limit):
        proposal = decoder.propose()
        items.append(proposal.token)
        if not decoder.commit(proposal, current_revision=decoder.snapshot.version):
            raise AssertionError("valid token was dropped")
        if proposal.token == END:
            break
    return decoded(items)


def expected_answer(subject, relation, target):
    return f"according to the record {subject} {relation} {target} . <end>"


def test_case(path, model, prefix_model, row, control, case_id):
    with MutableGraph(path) as graph:
        fixture = materialize(graph, row, "query")
        other = materialize(graph, control, "unrelated")
        cache = KnowledgeCache(model, encode_field, entries=3)
        original = read(graph, fixture)
        unrelated = read(graph, other)
        assert original.complete and unrelated.complete
        changed_state = start(cache, row["question"], original)
        state = changed_state.state
        cached = changed_state.propose()
        first = stream(start(cache, row["question"], original))
        distant_before = stream(start(cache, control["question"], unrelated))
        device = prefix_model.tokens.weight.device
        prefix_before = text_answer(prefix_model, row["question"], original, device)
        identifiers, labels, scores, _ = fixture
        target = next(value for value in names()["test"] if value not in identifiers and value != row["target"])
        target_id = register_concept(graph, "replacement", f"query:{target}", (), source="fixture")["concept"]
        labels[target_id] = target
        subject = identifiers[row["subject"]]
        relation = RELATIONS.index(row["relation"]) + 1
        old = subject, relation, identifiers[row["target"]]
        new = subject, relation, target_id
        scores[new] = 1.
        began = perf_counter_ns()
        graph.apply("correct", (Edit(*old, "query", False), Edit(*new, "correction", True)))
        revised = read(graph, fixture)
        assert not changed_state.commit(cached, current_revision=revised.version)
        changed_state.refresh(revised)
        elapsed = perf_counter_ns() - began
        assert changed_state.state is state and revised.complete
        assert any(fact.edge == new and fact.sources == ("correction",) for fact in revised.facts)
        second = stream(changed_state)
        distant_after = stream(start(cache, control["question"], read(graph, other)))
        prefix_after = text_answer(prefix_model, row["question"], revised, device)
        graph.revoke("retract correction", "correct")
        restored = read(graph, fixture)
        third = stream(start(cache, row["question"], restored))
        prefix_restored = text_answer(prefix_model, row["question"], restored, device)
        assert restored.fields == original.fields and restored.facts == original.facts
        assert first == third and distant_before == distant_after and prefix_restored == prefix_before
        return {"case": case_id, "original": first, "revised": second, "restored": third,
                "prefix_original": prefix_before, "prefix_revised": prefix_after, "prefix_restored": prefix_restored,
                "expected_original": row["answer"], "expected_revised": expected_answer(row["subject"], row["relation"], target),
                "unrelated": distant_before, "unrelated_unchanged": distant_before == distant_after,
                "stale_token_rejected": True, "text_state_reused": True, "initial_version": original.version,
                "updated_version": revised.version, "restored_version": restored.version, "write_to_refresh_ns": elapsed,
                "largest_compiled_cache_bytes": max(value.cache_bytes for value in cache.cache.values())}


def text_answer(model, question, snapshot, device):
    fields = [(*items, fact.support) for items, fact in zip(snapshot.fields, snapshot.facts, strict=True)]
    tokens = fact_prefix(fields) + encode_words(question)
    return decoded(generate(model, tokens, device))


def load(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["format"] != "pbslm.knowledge_lm.v1" or tuple(saved["vocabulary"]) != VOCAB:
        raise ValueError("checkpoint architecture or tokenization differs")
    if saved["mode"] in ("kv", "pointer"):
        return load_language_model(path, device)[0]
    from models.duplex_lm import DuplexConfig
    from models.knowledge_lm import KnowledgeLM

    model = KnowledgeLM(DuplexConfig(**saved["config"]), saved["field_width"], knowledge=False)
    model.load_state_dict(saved["state"])
    return model.to(device).eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cases", type=int, default=64)
    parser.add_argument("--mode", choices=("kv", "pointer"), default="kv")
    args = parser.parse_args()
    if args.cases < 1:
        parser.error("provide at least one replay")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    model, prefix_model = (load(args.models / f"{mode}.pt", device) for mode in (args.mode, "prefix"))
    records = json.loads((args.models / "heldout_entities.json").read_bytes())
    positives = [row for row in records if row["target"] is not None]
    traces = []
    for case_id, row in enumerate(positives[:args.cases]):
        with TemporaryDirectory(dir=args.output) as temporary:
            traces.append(test_case(Path(temporary) / "graph.sqlite", model, prefix_model, row,
                                    positives[(case_id + 1) % len(positives)], case_id))
    counts = Counter()
    for row in traces:
        counts.update(cases=1, original_correct=row["original"] == row["expected_original"],
                      revised_correct=row["revised"] == row["expected_revised"],
                      both_versions_correct=row["original"] == row["expected_original"] and
                      row["revised"] == row["expected_revised"],
                      prefix_original_correct=row["prefix_original"] == row["expected_original"],
                      prefix_revised_correct=row["prefix_revised"] == row["expected_revised"],
                      unrelated_unchanged=row["unrelated_unchanged"], stale_token_rejected=row["stale_token_rejected"],
                      exact_output_restored=row["original"] == row["restored"], text_state_reused=row["text_state_reused"])
    atomic_json(args.output / "traces.json", traces)
    atomic_json(args.output / "report.json", {"phase": "complete", "counts": dict(counts), "device": str(device),
                "write_to_kv_refresh": quantiles([row["write_to_refresh_ns"] for row in traces]),
                "compiled_cache_bytes": max(row["largest_compiled_cache_bytes"] for row in traces),
                "trace_sha256": file_sha256(args.output / "traces.json"),
                "model_sha256": file_sha256(args.models / f"{args.mode}.pt"),
                "provenance": capture(("evaluation/knowledge_lm_revision.py", "runtime/knowledge_lm.py",
                                       "models/knowledge_lm.py"))})


if __name__ == "__main__":
    main()
