"""Read and edit a compiled graph through newline-delimited JSON."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys

from models.file_hash import file_sha256
from models.graph_codes import GraphCodes
from runtime.concept_memory import (
    Binding, concept_anchor_candidates, concept_association, concept_path, correct_concept_alias, ingest_concept_fact,
    register_concept, resolve_concept, withdraw_concept_support,
)
from runtime.graph_association import AssociationExample, PathProgram, association, path_candidates
from runtime.graph_archive import export_archive, restore_archive
from runtime.mutable_graph import Edit, GraphVersionChanged, MutableGraph


def dispatch(graph, command, *, relation_model=None, concept_model=None):
    """Resolve one request against the current database."""
    if not isinstance(command, dict):
        raise ValueError("request must be an object")
    operation = command.get("operation")
    if operation == "entities":
        names = command["names"]
        if not isinstance(names, list):
            raise ValueError("names must be a list")
        return {"ids": graph.entity_ids(names)}
    if operation == "register_concept":
        return register_concept(graph, command["token"], command["key"], command.get("aliases", ()),
                                source=command["source"], examples=command.get("examples", ()),
                                definitions=command.get("definitions", ()),
                                part_of_speech=command.get("part_of_speech"))
    if operation == "withdraw_concept_support":
        return withdraw_concept_support(graph, command["token"], command["concept"], aliases=command.get("aliases", ()),
                                        examples=command.get("examples", ()), source=command["source"],
                                        definitions=command.get("definitions", ()),
                                        part_of_speech=command.get("part_of_speech"))
    if operation == "correct_concept_alias":
        return correct_concept_alias(graph, command["token"], command["old"], command["new"], text=command["text"],
                                     language=command["language"], source=command["source"],
                                     part_of_speech=command.get("part_of_speech"))
    if operation == "resolve_concept":
        with graph.snapshot() as view:
            return resolve_concept(view, Binding(**command["binding"]))
    if operation == "propose_concept":
        if concept_model is None:
            raise ValueError("provide --concept-metric and --concept-encoder")
        return concept_model.propose(graph, command["tokens"], command["position"], form=command.get("form"),
                                     part_of_speech=command.get("part_of_speech"))
    if operation == "concept_path":
        return concept_path(graph, Binding(**command["binding"]), command["relations"], repeat=command.get("repeat", False))
    if operation == "concept_anchor_candidates":
        return concept_anchor_candidates(graph, Binding(**command["binding"]), command["relations"],
                                         Binding(**command["anchor"]), repeat=command.get("repeat", False))
    if operation in ("ingest_concept_fact", "confirm_concept_fact"):
        confirmation = command["confirmation"] if operation == "confirm_concept_fact" else None
        if operation == "confirm_concept_fact" and confirmation is None:
            raise ValueError("confirmed intake requires explicit concept IDs and the graph version")
        return ingest_concept_fact(graph, command["token"], Binding(**command["subject"]), command["relation"],
                                   Binding(**command["target"]), source=command["source"],
                                   present=command.get("present", True), confirmation=confirmation)
    if operation == "apply":
        return graph.apply(command["token"], [Edit(**record) for record in command["edits"]])
    if operation == "revoke":
        return graph.revoke(command["token"], command["target"])
    if operation == "row":
        with graph.snapshot() as snapshot:
            subject, relation = command["subject"], command["relation"]
            targets = snapshot.row(subject, relation)
            return {"version": snapshot.version, "targets": targets,
                    "sources": [snapshot.sources(subject, relation, target) for target in targets]}
    if operation == "reason":
        flags = ("transitive", "repeat", "remember", "targets_only", "shared_proofs")
        options = {key: command[key] for key in (*flags, "max_rows", "max_edges")
                   if key in command}
        for name in flags:
            if name in options and type(options[name]) is not bool:
                raise ValueError(f"{name} must be boolean")
        return graph.reason(command["start"], command["relations"], **options)
    if operation in ("associate", "concept_associate"):
        if "programs" in command:
            programs = tuple(PathProgram(tuple(entry["relations"]), entry.get("repeat", False))
                             for entry in command["programs"])
        else:
            programs = path_candidates(command["alphabet"], command.get("maximum_length", 2))
        options = {"functional_relations": command.get("functional_relations", ()),
                   "max_rows": command.get("max_rows", 4096), "max_edges": command.get("max_edges", 65536)}
        if operation == "concept_associate":
            examples = [(Binding(**entry["start"]), tuple(Binding(**target) for target in entry["targets"]))
                        for entry in command.get("examples", ())]
            return concept_association(graph, Binding(**command["binding"]), programs, examples=examples, **options)
        examples = tuple(AssociationExample(entry["start"], tuple(entry["targets"])) for entry in command.get("examples", ()))
        return association(graph, command["start"], programs, examples=examples, **options)
    if operation == "propose_relations":
        from models.graph_relation_text import Mention, tokenize

        if relation_model is None:
            raise ValueError("load a relation classifier with --relation-checkpoint")
        model, threshold = relation_model
        tokens = command["tokens"] if "tokens" in command else tokenize(command["text"])
        mentions = [Mention(**record) for record in command["mentions"]]
        return {"candidates": model.propose(tokens, mentions, threshold=threshold)}
    raise ValueError("unknown graph operation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--packed-base", type=Path)
    parser.add_argument("--page-shift", type=int, default=10)
    parser.add_argument("--target-block-rows", type=int, default=0)
    parser.add_argument("--relation-checkpoint", type=Path)
    parser.add_argument("--relation-encoder", type=Path)
    parser.add_argument("--relation-device", default="cpu")
    parser.add_argument("--concept-metric", type=Path)
    parser.add_argument("--concept-encoder", type=Path)
    parser.add_argument("--concept-device", default="cpu")
    parser.add_argument("--concept-single-pass", type=Path)
    parser.add_argument("--concept-gloss", type=Path)
    parser.add_argument("--concept-gloss-limit", type=int, default=8)
    archive = parser.add_mutually_exclusive_group()
    archive.add_argument("--export", type=Path)
    archive.add_argument("--restore", type=Path)
    args = parser.parse_args()
    if bool(args.concept_metric) != bool(args.concept_encoder):
        parser.error("provide both --concept-metric and --concept-encoder")
    if (args.concept_single_pass or args.concept_gloss) and not args.concept_metric:
        parser.error("concept scoring options require the concept metric and encoder")
    with ExitStack() as resources:
        base, identity = None, None
        if args.packed_base:
            base = resources.enter_context(GraphCodes(args.packed_base, packed_exact=True))
            identity = file_sha256(args.packed_base / "manifest.json")
        if args.restore:
            print(json.dumps(restore_archive(args.restore, args.database, base=base, base_identity=identity)))
            return
        graph = resources.enter_context(MutableGraph(args.database, base=base, base_identity=identity,
                                                       page_shift=args.page_shift,
                                                       target_block_rows=args.target_block_rows))
        if args.export:
            print(json.dumps(export_archive(graph, args.export)))
            return
        relation_model = None
        concept_model = None
        if args.concept_metric:
            from runtime.concept_proposer import ConceptProposer

            concept_model = ConceptProposer(args.concept_encoder, args.concept_metric, args.concept_device,
                                            single_pass=args.concept_single_pass, gloss_checkpoint=args.concept_gloss,
                                            gloss_limit=args.concept_gloss_limit)
        if args.relation_checkpoint:
            if args.relation_encoder:
                from models.graph_relation_encoder import ContextRelationModel

                relation_model = ContextRelationModel.load(
                    args.relation_checkpoint, args.relation_encoder, args.relation_device)
            else:
                from models.graph_relation_text import GraphRelationText

                relation_model = GraphRelationText.load(args.relation_checkpoint)
        for line in sys.stdin:
            if not line.strip():
                continue
            try:
                result = {"ok": True, **dispatch(graph, json.loads(line), relation_model=relation_model,
                                                  concept_model=concept_model)}
            except (TypeError, ValueError, KeyError, GraphVersionChanged) as error:
                result = {"ok": False, "error": str(error)}
            print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
