"""Measure end-to-end textual associations on frozen, editable synthetic worlds."""

import argparse
from collections import Counter
from copy import deepcopy
import gzip
import json
from pathlib import Path
import random
import resource
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import torch

from evaluation.graph_relation_contextual import fit_features, score, train, training_features
from evaluation.graph_relation_documents import measure_edges
from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json, check, quantiles
from models.file_hash import file_sha256
from models.graph_relation_encoder import RelationEncoder
from models.graph_relation_text import tokenize
from runtime.graph_association import AssociationExample, association, path_candidates
from runtime.mutable_graph import Edit, MutableGraph


RELATIONS = (1, 2, 3)
WORDS = {1: ("authorizes", "authorized", "empowers", "empowered"), 2: ("audits", "audited", "inspects", "inspected"),
         3: ("appoints", "appointed", "designates", "designated")}
FRAMES = {
    "train": ("{h} {v} {t}.", "{t} was {p} by {h}.",
              "{h} formally {v} {t} under the agreement.", "The order says {t} was {p} by {h}."),
    "dev": ("Yesterday, {h} {v} {t}.", "{t} has been {p} by {h}, the office says."),
    "test": ("After the vote, {h} {v} {t}.", "The office confirmed that {t} was {p} by {h} on Monday."),
}
DENIALS = {"train": ("{h} never {v} {t}.", "{t} was not {p} by {h}."),
           "dev": ("{h} {v} nobody, including {t}.", "{t} was never {p} by {h}."),
           "test": ("The record denies that {h} {v} {t}.", "Contrary to rumors, {t} was not {p} by {h}.")}


def make_world(seed, index, partition, *, new_words=False):
    rng = random.Random(f"{seed}:{index}:{partition}")
    length = rng.choice((2, 3, 4))
    path = tuple(rng.choice(RELATIONS) for _ in range(length))
    names = [f"{partition.title()}-{index}-{slot}" for slot in range(1, 2 * length + 4)]
    notes = [(step + 1, relation, step + 2, True) for step, relation in enumerate(path)]
    notes += [(index + 1, relation, index + length + 2, False) for index, relation in enumerate(path)]
    rng.shuffle(notes)
    doc = {"title": names[0], "sents": [], "labels": [], "vertexSet": [[] for _ in names]}
    for sentence, (head, relation, tail, asserted) in enumerate(notes):
        active, passive = WORDS[relation][2:] if new_words else WORDS[relation][:2]
        frame = rng.choice(FRAMES[partition] if asserted else DENIALS[partition])
        first, last = names[head - 1], names[tail - 1]
        marked = tokenize(frame.format(h="@HEAD", t="@TAIL", v=active, p=passive))
        words = []
        index = 0
        while index < len(marked):
            if marked[index:index + 2] in (["@", "HEAD"], ["@", "TAIL"]):
                entity, name = (head, first) if marked[index + 1] == "HEAD" else (tail, last)
                span = [len(words), len(words) + 1]
                doc["vertexSet"][entity - 1].append({"sent_id": sentence, "pos": span, "type": "ORG"})
                words.append(name)
                index += 2
            else:
                words.append(marked[index])
                index += 1
        doc["sents"].append(words)
        if asserted:
            doc["labels"].append({"r": f"P{relation}", "h": head - 1, "t": tail - 1, "evidence": [sentence]})
    return doc, path


def build_examples(graph, offset, path):
    start = offset + 256
    edits = [Edit(start + hop, relation, start + hop + 1, "demonstration", True)
             for hop, relation in enumerate(path)]
    graph.apply(f"example-{offset}", edits)
    return (AssociationExample(start, (start + len(path),)),)


def audit(graph, prepared, predictions, threshold):
    counts, traces, durations = Counter(), [], []
    programs = path_candidates(RELATIONS, 4)
    for (index, _, path), (gold, raw) in zip(prepared, predictions, strict=True):
        offset = (index + 1) * 512
        start, target = offset + 1, offset + len(path) + 1
        example = build_examples(graph, offset, path)
        predicted = [Edit(offset + h, rel, offset + t, f"note-{index}-{line}", True)
                     for (h, rel, t), (probability, line) in sorted(raw.items()) if probability >= threshold]
        if predicted:
            graph.apply(f"observed-{index}", predicted)
        began = perf_counter_ns()
        answer = association(graph, start, programs, examples=example, functional_relations=RELATIONS)
        durations.append(perf_counter_ns() - began)
        proof = answer["alternatives"][0]["proofs"][0] if answer["status"] == "answered" else []
        exact = (answer["target"] == target and len(proof) == len(path)
                 and all(int(step["sources"][0].rsplit("-", 1)[1])
                         in gold.get((step["edge"][0] - offset, step["edge"][1], step["edge"][2] - offset), ())
                         for step in proof))
        counts.update(queries=1, answered=int(bool(proof)), correct=int(answer["target"] == target),
                      complete_evidence=int(exact), errors=int(bool(proof) and answer["target"] != target))
        counts[f'decision_{answer["status"]}'] += 1
        traces.append({"document_id": index, "depth": len(path), "expected": target, "answer": answer,
                       "matches_annotation": exact})

        if exact:
            edge = proof[-1]["edge"]
            old_source, = proof[-1]["sources"]
            replacement = offset + 128
            updates = [Edit(*edge, old_source, False),
                       Edit(edge[0], edge[1], replacement, "verified-update", True)]
            graph.apply(f"change-{index}", updates)
            revised = association(graph, start, programs, examples=example, functional_relations=RELATIONS)
            check(revised["target"] == replacement, "verified edit did not change inferred answer")
            graph.apply(f"conflict-{index}", [Edit(*edge, "independent-report", True)])
            ambiguous = association(graph, start, programs, examples=example, functional_relations=RELATIONS)
            check(ambiguous["status"] == "conflict", "two competing targets did not trigger abstention")
            graph.revoke(f"remove-conflict-{index}", f"conflict-{index}")
            graph.revoke(f"restore-{index}", f"change-{index}")
            restored = association(graph, start, programs, examples=example, functional_relations=RELATIONS)
            check(restored["target"] == target and restored["alternatives"] == answer["alternatives"],
                  "retracting corrections did not restore exact evidence")
            counts["verified_edit_conflict_restore"] += 1
    return {**counts, "association_latency": quantiles(durations)}, traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=905089)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--adapt-checkpoint", type=Path)
    parser.add_argument("--adapt-documents", type=int, default=12)
    parser.add_argument("--replay-documents", type=int, default=0)
    parser.add_argument("--matched-threshold", type=float, default=.5)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    fitting = [(index, make_world(args.seed, index, "train")[0]) for index in range(800)]
    dev = [(index, make_world(args.seed, index, "dev")[0]) for index in range(128)]
    tests = {label: [(index, *make_world(args.seed, index, "test", new_words=new_words)) for index in range(192)]
             for label, new_words in (("heldout_templates", False), ("heldout_verbs", True))}
    encoder = RelationEncoder(args.encoder, args.device)
    adaptation = None
    if args.adapt_checkpoint:
        if not 1 <= args.adapt_documents <= 128:
            parser.error("adaptation requires between 1 and 128 independent demonstration documents")
        if not 0 <= args.replay_documents <= 128:
            parser.error("replay requires between 0 and 128 independent original-verb documents")
        from models.graph_relation_encoder import ContextRelationModel

        torch.manual_seed(args.seed)
        saved = torch.load(args.adapt_checkpoint, map_location="cpu", weights_only=True)
        model = ContextRelationModel(encoder.width, RELATIONS).to(encoder.device)
        model.load_state_dict(saved["weights"])
        original = deepcopy(model).eval()
        # Train and validation use different identities and the train/dev wording families.
        demonstrations = [(index, make_world(args.seed ^ 829, index + 10000, "train", new_words=True)[0])
                          for index in range(args.adapt_documents)]
        validation = [(index, make_world(args.seed ^ 913, index + 20000, "dev", new_words=True)[0]) for index in range(96)]
        replay = [(index, make_world(args.seed ^ 651, index + 30000, "train")[0])
                  for index in range(args.replay_documents)]
        new_features, new_labels = training_features(encoder, demonstrations, RELATIONS, args.seed ^ 598)
        features, labels = new_features, new_labels
        if replay:
            old_features, old_labels = training_features(encoder, replay, RELATIONS, args.seed ^ 394)
            features = torch.cat((features, old_features))
            labels = torch.cat((labels, old_labels))
        examples = len(labels)
        losses = fit_features(model, features, labels, encoder.device, args.seed, 48, learning_rate=.001)
        dev = validation + dev
        adaptation = {"demonstrations": args.adapt_documents, "supervised_pairs": len(new_labels),
                      "replay_documents": len(replay), "supervised_pairs_with_replay": examples,
                      "starting_weights_sha256": file_sha256(args.adapt_checkpoint),
                      "new_verb_validation_documents": len(validation)}
    else:
        model, losses, examples = train(encoder, fitting, RELATIONS, args.seed, 24)
    dev_scores, _ = score(encoder, model, dev)
    cutoffs = (.2, .5, .65, .8, .9, .95, .98, .99)
    development = {value: measure_edges(dev_scores, value) for value in cutoffs}
    threshold = max(development, key=lambda value: (development[value]["f1"], value))
    results, traces = {}, {}
    for name, worlds in tests.items():
        scored, timings = score(encoder, model, [(index, doc) for index, doc, _ in worlds])
        with TemporaryDirectory(dir=args.output) as folder:
            database = Path(folder) / "worlds.sqlite"
            with MutableGraph(database, page_shift=7) as graph:
                chains, predictions = audit(graph, worlds, scored, threshold)
            results[name] = {"edges": measure_edges(scored, threshold), "association": chains,
                             "knowledge_bytes": database.stat().st_size, "proposal_latency": quantiles(timings)}
        traces[name] = predictions
        if adaptation is not None:
            baseline_scores, _ = score(encoder, original, [(index, doc) for index, doc, _ in worlds])
            results[name]["frozen_head_at_matched_threshold"] = measure_edges(baseline_scores, threshold)
            fixed = {}
            for setting, inputs in (("frozen", baseline_scores), ("adapted", scored)):
                with TemporaryDirectory(dir=args.output) as folder:
                    with MutableGraph(Path(folder) / "worlds.sqlite", page_shift=7) as graph:
                        fixed[setting], _ = audit(graph, worlds, inputs, args.matched_threshold)
            results[name]["fixed_threshold_associations"] = {"threshold": args.matched_threshold, **fixed}
    fixture = args.output / "heldout.json.gz"
    with gzip.GzipFile(filename=str(fixture), mode="wb", mtime=0) as output:
        output.write(json.dumps({"worlds": tests, "predictions": traces}, separators=(",", ":")).encode())
    checkpoint = args.output / "synthetic.pt"
    torch.save(model.checkpoint(threshold), checkpoint)
    atomic_json(args.output / "report.json", {
        "phase": "complete", "seed": args.seed, "train_rows": examples, "losses": losses, "threshold": threshold,
        "adaptation": adaptation,
        "development": development, "tests": results, "fixture_sha256": file_sha256(fixture),
        "head_sha256": file_sha256(checkpoint), "head_bytes": checkpoint.stat().st_size,
        "parameters": sum(parameter.numel() for module in (model, encoder.model) for parameter in module.parameters()),
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "provenance": capture(("evaluation/graph_association_synthetic.py", "evaluation/graph_relation_contextual.py",
                               "runtime/graph_association.py", "models/graph_relation_encoder.py")),
    })


if __name__ == "__main__":
    main()
