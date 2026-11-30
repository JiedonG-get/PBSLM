"""Score a tuple or stream token predictions from a live concept graph."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict
import json
from pathlib import Path
import sys

import torch

from models.duplex_lm import DuplexConfig
from models.knowledge_lm import KnowledgeLM
from models.tuple_verifier import TupleVerifier
from runtime.knowledge_lm import (
    KnowledgeCache, KnowledgeDecoder, fact_page, generate_field_actions, read_facts, read_unique_path,
)
from runtime.knowledge_shards import KnowledgeShards, ShardEdit
from runtime.mutable_graph import Edit, MutableGraph, checked_id


def load_language_model(checkpoint, device):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["format"] == "pbslm.knowledge_lm_field_actions.v1":
        model = KnowledgeLM(DuplexConfig(**saved["config"]), saved["field_width"])
        model.load_state_dict(saved["state"])
        return model.to(device).eval(), None
    if saved["format"] != "pbslm.knowledge_lm.v1" or saved["mode"] not in ("kv", "pointer"):
        raise ValueError("provide a structured PBSLM checkpoint")
    model = KnowledgeLM(DuplexConfig(**saved["config"]), saved["field_width"], pointer=saved["mode"] == "pointer")
    model.load_state_dict(saved["state"])
    return model.to(device).eval(), tuple(saved["vocabulary"])


def generate(graph, request, model, vocabulary):
    addresses = tuple(tuple(checked_id(value) for value in address) for address in request.get("addresses", ()))
    path = request.get("path")
    if bool(addresses) == bool(path):
        raise ValueError("provide either fact addresses or a functional path")
    labels = {checked_id(int(key)): value for key, value in request.get("field_labels", {}).items()}
    maximum = request.get("max_tokens", 100 if vocabulary is None else 32)
    if type(maximum) is not int or not 1 <= maximum <= 512:
        raise ValueError("max_tokens must be in [1, 512]")
    scores = {tuple(entry["edge"]): entry["support"] for entry in request.get("tuple_scores", ())}
    focus = request.get("focus")
    if focus is not None:
        focus = tuple(checked_id(value) for value in focus)
        if len(focus) != 2:
            raise ValueError("focus identifies a subject and relation")

    def current():
        if path:
            return read_unique_path(graph, path["start"], path["relations"],
                                    field_name=None if not labels else lambda _, identity: labels[identity])
        return "complete", read_facts(graph, addresses, max_facts=request.get("max_facts", 16), scores=scores,
                                      field_name=None if not labels else lambda _, identity: labels[identity], focus=focus)

    status, snapshot = current()
    if status != "complete":
        return {"status": status, "version": snapshot.version}
    if not snapshot.complete or (vocabulary is not None and not snapshot.facts):
        return {"status": "insufficient_evidence", "version": snapshot.version}
    if focus is not None and sum(fact.edge[:2] == focus and fact.support >= .5 for fact in snapshot.facts) != 1:
        return {"status": "insufficient_or_conflicting_evidence", "version": snapshot.version}
    if vocabulary is None:
        def emit(value, revision, proof):
            event = {"event": "byte_token", "token": value + 3, "byte": value, "version": revision}
            if proof is not None:
                event["evidence"] = proof
            print(json.dumps(event, ensure_ascii=False), flush=True)

        return generate_field_actions(graph, model, request["prompt"], snapshot, emit, maximum=maximum,
                                      max_bytes=request.get("max_bytes", 4096))

    tokens = {word: index for index, word in enumerate(vocabulary)}
    vocabulary_end = tokens["<end>"]

    def encode(words):
        return [tokens[word] for word in words.split()]

    def field(value):
        encoded = encode(value)
        if not 1 <= len(encoded) <= model.field_width:
            raise ValueError("a fact label exceeds the checkpoint's field width")
        return [*encoded, *([tokens["<pad>"]] * (model.field_width - len(encoded)))]

    decoder = KnowledgeDecoder(KnowledgeCache(model, field))
    decoder.push(encode(request["prompt"]))
    decoder.refresh(snapshot)
    output = []
    for _ in range(maximum):
        proposal = decoder.propose()
        with graph.revision_fence(proposal.revision) as fresh:
            if fresh and decoder.commit(proposal, current_revision=proposal.revision):
                token = vocabulary[proposal.token]
                output.append(token)
                print(json.dumps({"event": "token", "token": token, "version": proposal.revision}, ensure_ascii=False),
                      flush=True)
            else:
                fresh = False
        if not fresh:
            return {"status": "revision_changed", "version": current()[1].version, "tokens": output}
        if proposal.token == vocabulary_end:
            break
    return {"status": "complete" if output[-1] == "<end>" else "token_budget_reached",
            "version": snapshot.version, "tokens": output,
            "evidence": [{"edge": fact.edge, "sources": fact.sources} for fact in snapshot.facts]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path)
    parser.add_argument("--shards", type=Path)
    parser.add_argument("--page-shift", type=int, default=10)
    parser.add_argument("--target-block-rows", type=int)
    parser.add_argument("--language-model", type=Path)
    parser.add_argument("--tuple-verifier", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    with ExitStack() as stack:
        catalog = stack.enter_context(MutableGraph(args.database, page_shift=args.page_shift)) if args.database else None
        graph = (KnowledgeShards(args.shards, catalog=catalog, target_block_rows=args.target_block_rows)
                 if args.shards else catalog)
        lm = load_language_model(args.language_model, args.device) if args.language_model else None
        verifier = TupleVerifier.load(args.tuple_verifier) if args.tuple_verifier else None
        for line in sys.stdin:
            if not line.strip():
                continue
            try:
                request = json.loads(line)
                if request["operation"] == "score" and verifier is not None:
                    model, temperature = verifier
                    result = {"scores": model.score([(row["evidence"], row["fields"]) for row in request["tuples"]],
                                                     temperature=temperature)}
                elif request["operation"] == "generate" and lm is not None and graph is not None:
                    result = generate(graph, request, *lm)
                elif request["operation"] == "facts" and graph is not None:
                    result = fact_page(graph, request["subject"], request["relation"], after=request.get("after", 0),
                                       limit=request.get("limit", 64))
                elif request["operation"] == "path" and graph is not None:
                    status, snapshot = read_unique_path(graph, request["start"], request["relations"])
                    result = {"status": status, "version": snapshot.version,
                              "facts": [asdict(fact) for fact in snapshot.facts]}
                elif request["operation"] == "add_volume" and isinstance(graph, KnowledgeShards):
                    graph.add_volume(request["path"], first_shard=request["first_shard"])
                    result = {"status": "volume_added"}
                elif request["operation"] == "apply" and graph is not None:
                    edited = graph.apply(request["token"], [Edit(**item) for item in request["edits"]])
                    result = asdict(edited) if isinstance(edited, ShardEdit) else edited
                elif request["operation"] == "revoke" and graph is not None:
                    event = request["event"]
                    if isinstance(graph, KnowledgeShards):
                        event = ShardEdit(event["shard"], event["token"], {})
                    revoked = graph.revoke(request["token"], event)
                    result = asdict(revoked) if isinstance(revoked, ShardEdit) else revoked
                else:
                    raise ValueError("load the requested model and its required graph")
                print(json.dumps(result, ensure_ascii=False), flush=True)
            except (ValueError, KeyError, TypeError, OSError) as error:
                print(json.dumps({"error": str(error)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
