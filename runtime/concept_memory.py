"""Versioned concept identities, context-sensitive alias binding, and guarded intake."""

from dataclasses import asdict, dataclass
import json
import re
import unicodedata

from runtime.mutable_graph import Edit, GraphVersionChanged, MAX_ID, checked_text, json_bytes


ACTIVE = MAX_ID
ALIAS = MAX_ID - 1
EXAMPLE = MAX_ID - 2
PREFIX = "@pbslm:concept:"
TOKEN = re.compile(r"[\u3400-\u9fff]|[^\W_\u3400-\u9fff]+", re.UNICODE)
STOP = frozenset("a an the in to of at was is that with he she it which on by and for".split())


def normalized(value):
    return " ".join(unicodedata.normalize("NFKC", checked_text(value)).casefold().split())


def node(kind, *fields):
    return PREFIX + json_bytes((kind, *fields)).decode()


def context_terms(text):
    value = unicodedata.normalize("NFKC", text).casefold()
    terms = set(TOKEN.findall(value))
    terms.update(a + b for a, b in zip(value, value[1:])
                 if "\u3400" <= a <= "\u9fff" and "\u3400" <= b <= "\u9fff")
    return terms - STOP


def features(text, form):
    return context_terms(text) - context_terms(form)


@dataclass(frozen=True)
class Binding:
    text: str
    context: str
    language: str

    def __post_init__(self):
        checked_text(self.text)
        checked_text(self.language)
        if not isinstance(self.context, str):
            raise ValueError("context must be text")


def register_concept(graph, token, key, aliases, *, source, examples=()):
    """Add a confirmed concept, aliases and context evidence in a reversible event."""
    identity, edits = registration(graph, key, aliases, source=source, examples=examples)
    return {"concept": identity, **graph.apply(token, edits)}


def registration(graph, key, aliases, *, source, examples=()):
    """Prepare a concept registration for use in a batch of confirmed edits."""
    checked_text(source)
    concept = node("identity", checked_text(key))
    alias_keys = sorted({node("alias", normalized(language), normalized(text)) for language, text in aliases})
    example_keys = sorted({node("example", normalized(language), checked_text(text)) for language, text in examples})
    identity, *ids = graph.entity_ids((concept, *alias_keys, *example_keys))
    alias_ids, example_ids = ids[:len(alias_keys)], ids[len(alias_keys):]
    edits = [Edit(identity, ACTIVE, identity, source, True)]
    edits.extend(Edit(alias_id, ALIAS, identity, source, True) for alias_id in alias_ids)
    edits.extend(Edit(identity, EXAMPLE, example_id, source, True) for example_id in example_ids)
    return identity, edits


def resolve_concept(view, binding, *, minimum_overlap=2, minimum_margin=.15):
    """Rank contextual evidence for active senses of a normalized surface form."""
    form = normalized(binding.text)
    lang = normalized(binding.language)
    hit = view.db.execute("SELECT id FROM entities WHERE name=?", (node("alias", lang, form),)).fetchone()
    candidates = () if hit is None else view.row(hit[0], ALIAS)
    evidence = features(binding.context, form)
    ranked = []
    for identity in candidates:
        if identity not in view.row(identity, ACTIVE):
            continue
        overlap = set()
        score = 0.
        for example in view.row(identity, EXAMPLE):
            row = view.db.execute("SELECT name FROM entities WHERE id=?", (example,)).fetchone()
            if row is None or not row[0].startswith(PREFIX):
                continue
            name, = row
            record = json.loads(name[len(PREFIX):])
            if len(record) != 3 or record[:2] != ["example", lang]:
                continue
            support = features(record[2], form)
            matched = evidence & support
            if len(matched) < minimum_overlap:
                continue
            candidate_score = len(matched) / min(len(evidence), len(support))
            if (candidate_score, len(matched)) > (score, len(overlap)):
                score, overlap = candidate_score, matched
        ranked.append({"concept": identity, "score": score, "matched_features": sorted(overlap)})
    ranked.sort(key=lambda item: (-item["score"], item["concept"]))
    result = {"status": "unknown" if not ranked else "ambiguous", "concept": None,
              "version": view.version, "candidates": ranked}
    if ranked and ranked[0]["score"] > 0:
        second = ranked[1]["score"] if len(ranked) > 1 else 0
        if ranked[0]["score"] - second >= minimum_margin:
            result.update(status="resolved", concept=ranked[0]["concept"])
    return result


def ingest_concept_fact(graph, token, subject, relation, target, *, source, present=True):
    """Resolve both ends against one revision and commit only an unambiguous binding."""
    checked_text(token)
    checked_text(source)
    if type(relation) is not int or not 0 < relation < EXAMPLE:
        raise ValueError("provide a fact relation below the reserved concept relations")
    if type(present) is not bool:
        raise ValueError("fact presence must be boolean")
    request = {"subject": asdict(subject), "relation": relation, "target": asdict(target), "source": source,
               "present": present}
    with graph.snapshot() as view:
        saved = view.db.execute("SELECT payload,receipt FROM graph_events WHERE token=?", (token,)).fetchone()
        if saved is not None:
            payload, receipt = saved
            intake = json.loads(graph.event_payload(payload)).get("metadata", {}).get("concept_intake")
            if intake is None or intake["request"] != request:
                raise ValueError("an event token can only be replayed with the original concept request")
            return {"status": "committed", "subject": intake["subject"], "target": intake["target"],
                    "version": intake["subject"]["version"],
                    "receipt": {**json.loads(receipt), "replayed": True}}
        left, right = resolve_concept(view, subject), resolve_concept(view, target)
        outcome = {"status": "deferred", "subject": left, "target": right, "version": view.version}
        if left["concept"] is None or right["concept"] is None:
            return outcome
        edit = Edit(left["concept"], relation, right["concept"], source, present)
    try:
        receipt = graph.apply(token, (edit,), expected_version=outcome["version"],
                              metadata={"concept_intake": {"request": request, "subject": left, "target": right}})
    except GraphVersionChanged:
        return {**outcome, "status": "revision_changed"}
    return {**outcome, "status": "committed", "receipt": receipt}


def concept_path(graph, binding, relations, *, repeat=False):
    """Ground a query and return its source-backed path in the same snapshot."""
    with graph.snapshot() as view:
        resolved = resolve_concept(view, binding)
        identity = resolved["concept"]
        result = {"status": resolved["status"], "binding": resolved, "version": view.version,
                  "target": None, "evidence": []}
        if identity is None:
            return result
        path = view.path(identity, relations, repeat=repeat)
        if not path["complete"]:
            result["status"] = "budget_exhausted"
        elif len(path["targets"]) > 1:
            result["status"] = "conflict"
        elif not path["targets"]:
            result["status"] = "insufficient_evidence"
        else:
            for edge in path["proofs"][0]:
                result["evidence"].append({"edge": edge, "sources": view.sources(*edge)})
            (target,) = path["targets"]
            result.update(status="answered", target=target)
        return result


def concept_label(name):
    if name and name.startswith(PREFIX):
        record = json.loads(name[len(PREFIX):])
        if len(record) == 2 and record[0] == "identity":
            return record[1]
    return name
