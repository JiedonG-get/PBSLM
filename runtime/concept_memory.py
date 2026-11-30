"""Versioned concept identities, context-sensitive alias binding, and guarded intake."""

from dataclasses import asdict, dataclass
import json
import re
import unicodedata

from runtime.graph_association import AssociationExample, association_in_snapshot
from runtime.mutable_graph import (
    Edit, GraphVersionChanged, LOCAL_ID_START, MAX_ID, MutableGraph, checked_id, checked_text, json_bytes, traverse,
)


ACTIVE = MAX_ID
ALIAS = MAX_ID - 1
EXAMPLE = MAX_ID - 2
TYPED_ALIAS = MAX_ID - 3
DEFINITION = MAX_ID - 4
PREFIX = "@pbslm:concept:"
TOKEN = re.compile(r"[\u3400-\u9fff]|[^\W_\u3400-\u9fff]+", re.UNICODE)
STOP = frozenset("a an the in to of at was is that with he she it which on by and for".split())
PARTS_OF_SPEECH = {"n": "noun", "v": "verb", "a": "adjective", "s": "adjective", "r": "adverb",
                   "adj": "adjective", "adv": "adverb"}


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


def normalized_pos(value):
    label = normalized(value)
    return PARTS_OF_SPEECH.get(label, label)


@dataclass(frozen=True)
class Binding:
    text: str
    context: str
    language: str
    part_of_speech: str | None = None

    def __post_init__(self):
        checked_text(self.text)
        checked_text(self.language)
        if not isinstance(self.context, str):
            raise ValueError("context must be text")
        if self.part_of_speech is not None:
            checked_text(self.part_of_speech)

    def record(self):
        return {key: value for key, value in asdict(self).items() if value is not None}


def register_concept(graph, token, key, aliases, *, source, examples=(), definitions=(), part_of_speech=None):
    """Add a confirmed concept, aliases and context evidence in a reversible event."""
    identity, edits = registration(graph, key, aliases, source=source, examples=examples, definitions=definitions,
                                   part_of_speech=part_of_speech)
    return {"concept": identity, **graph.apply(token, edits)}


def lexical_nodes(aliases, examples, part_of_speech, *, definitions=()):
    alias_keys = {}
    part = normalized_pos(part_of_speech) if part_of_speech is not None else None
    for language, text in aliases:
        lang, surface = normalized(language), normalized(text)
        alias_keys[node("alias", lang, surface)] = ALIAS if part is None else TYPED_ALIAS
        if part is not None:
            alias_keys[node("alias_pos", lang, surface, part)] = ALIAS
    supporting_keys = {node("definition", normalized(language), checked_text(text)): DEFINITION
                       for language, text in definitions}
    supporting_keys.update({node("example", normalized(language), checked_text(text)): EXAMPLE
                            for language, text in examples})
    return dict(sorted(alias_keys.items())), dict(sorted(supporting_keys.items()))


def registration(graph, key, aliases, *, source, examples=(), definitions=(), part_of_speech=None):
    """Prepare a concept registration for use in a batch of confirmed edits."""
    checked_text(source)
    concept = node("identity", checked_text(key))
    alias_keys, supporting_keys = lexical_nodes(aliases, examples, part_of_speech, definitions=definitions)
    ordered_aliases = tuple(alias_keys)
    identity, *ids = graph.entity_ids((concept, *ordered_aliases, *supporting_keys))
    alias_ids, example_ids = ids[:len(alias_keys)], ids[len(alias_keys):]
    edits = [Edit(identity, ACTIVE, identity, source, True)]
    edits.extend(Edit(alias_id, alias_keys[name], identity, source, True)
                 for name, alias_id in zip(ordered_aliases, alias_ids, strict=True))
    edits.extend(Edit(identity, relation, support_id, source, True)
                 for relation, support_id in zip(supporting_keys.values(), example_ids, strict=True))
    return identity, edits


def withdraw_concept_support(graph, token, identity, *, aliases=(), examples=(), definitions=(), source, part_of_speech=None):
    """Retract named alias or usage evidence from one source without changing its concept ID."""
    identity = checked_id(identity)
    checked_text(source)
    alias_keys, supporting_keys = lexical_nodes(aliases, examples, part_of_speech, definitions=definitions)
    with graph.snapshot() as view:
        version = view.version
        result = view.db.execute("SELECT name FROM entities WHERE id=?", (identity,)).fetchone()
        if result is None or not result[0].startswith(PREFIX + '["identity",'):
            raise ValueError("provide an existing concept ID")
        nodes = {}
        for key in (*alias_keys, *supporting_keys):
            node_id = view.db.execute("SELECT id FROM entities WHERE name=?", (key,)).fetchone()
            if node_id is None:
                raise ValueError("withdrawals require existing alias, example or definition records")
            nodes[key] = node_id[0]
    edits = [Edit(nodes[key], relation, identity, source, False) for key, relation in alias_keys.items()]
    edits.extend(Edit(identity, relation, nodes[key], source, False) for key, relation in supporting_keys.items())
    return graph.apply(token, edits, expected_version=version)


def correct_concept_alias(graph, token, old, new, *, text, language, source, part_of_speech=None):
    """Move one source's alias binding between two active concepts in one graph revision."""
    checked_id(old)
    checked_id(new)
    checked_text(token)
    checked_text(source)
    if old == new:
        raise ValueError("the original and replacement concept must be distinct")
    nodes, _ = lexical_nodes(((language, text),), (), part_of_speech)
    request = {"old": old, "new": new, "aliases": dict(nodes), "source": source}
    with graph.snapshot() as view:
        previous = view.db.execute("SELECT payload,receipt FROM graph_events WHERE token=?", (token,)).fetchone()
        if previous is not None:
            payload, receipt = previous
            metadata = json.loads(graph.event_payload(payload)).get("metadata", {})
            if metadata.get("alias_correction") != request:
                raise ValueError("an event token can only be replayed with the original alias correction")
            return {**json.loads(receipt), "replayed": True}
        if old not in view.row(old, ACTIVE) or new not in view.row(new, ACTIVE):
            raise ValueError("both concepts must be active")
        edits = []
        for key, relation in nodes.items():
            row = view.db.execute("SELECT id FROM entities WHERE name=?", (key,)).fetchone()
            if row is None or source not in view.sources(row[0], relation, old):
                raise ValueError("the specified source does not support the original alias")
            alias_id, = row
            edits.extend((Edit(alias_id, relation, old, source, False), Edit(alias_id, relation, new, source, True)))
        version = view.version
    return graph.apply(token, edits, expected_version=version, metadata={"alias_correction": request})


def alias_candidates(view, lang, form, part_of_speech):
    suffix = (lang, form)
    lookups = [(node("alias", *suffix), ALIAS)]
    if part_of_speech is None:
        lookups.append((node("alias", *suffix), TYPED_ALIAS))
    else:
        lookups.append((node("alias_pos", *suffix, normalized_pos(part_of_speech)), ALIAS))
    found = {}
    for key, relation in lookups:
        item = view.db.execute("SELECT id FROM entities WHERE name=?", (key,)).fetchone()
        if item is not None:
            for identity in view.row(item[0], relation):
                found.setdefault(identity, []).append((item[0], relation, identity))
    return found


def resolve_concept(view, binding, *, minimum_overlap=2, minimum_margin=.15):
    """Rank contextual evidence for active senses of a normalized surface form."""
    form = normalized(binding.text)
    lang = normalized(binding.language)
    candidates = alias_candidates(view, lang, form, binding.part_of_speech)
    evidence = features(binding.context, form)
    ranked = []
    best_examples = {}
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
                best_examples[identity] = example
        ranked.append({"concept": identity, "score": score, "matched_features": sorted(overlap)})
    ranked.sort(key=lambda item: (-item["score"], item["concept"]))
    result = {"status": "unknown" if not ranked else "ambiguous", "concept": None,
              "version": view.version, "candidates": ranked}
    if ranked and ranked[0]["score"] > 0:
        second = ranked[1]["score"] if len(ranked) > 1 else 0
        if ranked[0]["score"] - second >= minimum_margin:
            concept = ranked[0]["concept"]
            example = (concept, EXAMPLE, best_examples[concept])
            result.update(status="resolved", concept=concept, witness={
                "aliases": [{"edge": list(edge), "sources": list(view.sources(*edge))} for edge in candidates[concept]],
                "example": {"edge": list(example), "sources": list(view.sources(*example))},
            })
    return result


def confirmed_binding(view, binding, identity):
    candidates = alias_candidates(view, normalized(binding.language), normalized(binding.text), binding.part_of_speech)
    aliases = candidates.get(identity, ())
    if aliases and identity in view.row(identity, ACTIVE):
        return {"status": "confirmed", "concept": identity, "version": view.version, "witness": {
            "aliases": [{"edge": list(edge), "sources": list(view.sources(*edge))} for edge in aliases],
        }}
    return {"status": "inactive_alias", "concept": None, "version": view.version}


def ingest_concept_fact(graph, token, subject, relation, target, *, source, present=True, confirmation=None):
    """Resolve both ends against one revision and commit only an unambiguous binding."""
    checked_text(token)
    checked_text(source)
    if type(relation) is not int or not 0 < relation < DEFINITION:
        raise ValueError("provide a fact relation below the reserved concept relations")
    if type(present) is not bool:
        raise ValueError("fact presence must be boolean")
    request = {"subject": subject.record(), "relation": relation, "target": target.record(), "source": source,
               "present": present}
    if confirmation is not None:
        if (not isinstance(confirmation, dict) or set(confirmation) != {"subject", "target", "version"}
                or type(confirmation["version"]) is not int or confirmation["version"] < 0):
            raise ValueError("a confirmation requires subject ID, target ID and a current graph version")
        checked_id(confirmation["subject"])
        checked_id(confirmation["target"])
        request["confirmation"] = confirmation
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
        if confirmation is None:
            left, right = resolve_concept(view, subject), resolve_concept(view, target)
        else:
            if confirmation["version"] != view.version:
                return {"status": "revision_changed", "version": view.version}
            left = confirmed_binding(view, subject, confirmation["subject"])
            right = confirmed_binding(view, target, confirmation["target"])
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
        relations = tuple(checked_id(relation) for relation in relations)
        if not relations or type(repeat) is not bool:
            raise ValueError("concept paths require a nonempty relation sequence and a boolean repeat option")
        evidence_view = ConceptEvidenceView(view)
        path = evidence_view.path(identity, relations, repeat=repeat)
        if not path["complete"]:
            result["status"] = "budget_exhausted"
        elif len(path["targets"]) > 1:
            result["status"] = "conflict"
        elif not path["targets"]:
            result["status"] = "insufficient_evidence"
        else:
            for edge in path["proofs"][0]:
                result["evidence"].append({"edge": edge, "sources": evidence_view.sources(*edge)})
            (target,) = path["targets"]
            result.update(status="answered", target=target)
        return result


def concept_association(graph, binding, programs, *, examples=(), **options):
    """Apply demonstration-guided association to context-bound concepts."""
    examples = tuple(examples)
    if len(examples) > 64:
        raise ValueError("supply no more than 64 examples")
    with graph.snapshot() as view:
        evidence = ConceptEvidenceView(view)
        root = evidence.resolve(binding)
        if root["concept"] is None:
            return {"status": root["status"], "version": view.version, "target": None, "binding": root}
        grounded = []
        resolutions = []
        for start, targets in examples:
            subjects = evidence.resolve(start)
            objects = [evidence.resolve(target) for target in targets]
            resolutions.append({"start": subjects, "targets": objects})
            if subjects["concept"] is None or any(record["concept"] is None for record in objects):
                return {"status": "unresolved_example", "version": view.version, "target": None, "binding": root,
                        "examples": resolutions}
            grounded.append(AssociationExample(subjects["concept"], tuple(record["concept"] for record in objects)))
        outcome = association_in_snapshot(evidence, root["concept"], programs, examples=grounded, **options)
        return {**outcome, "binding": root, "examples": resolutions}


def concept_anchor_candidates(graph, binding, relations, anchor, *, repeat=False):
    """Check which candidate senses have a witnessed path to a context-bound anchor."""
    relations = tuple(checked_id(value) for value in relations)
    if not relations or type(repeat) is not bool:
        raise ValueError("provide a relation path and boolean repeat option")
    with graph.snapshot() as view:
        evidence = ConceptEvidenceView(view)
        root, grounded = evidence.resolve(binding), evidence.resolve(anchor)
        result = {"version": view.version, "binding": root, "anchor": grounded, "candidates": []}
        if grounded["concept"] is None:
            return {**result, "status": "unresolved_anchor"}
        if not root["candidates"]:
            return {**result, "status": "unknown"}
        if len(root["candidates"]) > 64:
            return {**result, "status": "budget_exhausted"}
        for candidate in root["candidates"]:
            path = evidence.path(candidate["concept"], relations, repeat=repeat)
            if not path["complete"]:
                return {**result, "candidates": [], "status": "budget_exhausted"}
            if grounded["concept"] in path["targets"]:
                found = path["targets"].index(grounded["concept"])
                witness = [{"edge": edge, "sources": evidence.sources(*edge)} for edge in path["proofs"][found]]
                result["candidates"].append({**candidate, "evidence": witness})
        return {**result, "status": "proposal" if result["candidates"] else "insufficient_evidence"}


class ConceptEvidenceView:
    """Keep facts supported while the cited observations still bind to the same concepts."""

    def __init__(self, view):
        self.view = view
        self.version = view.version
        self._evidence = {}
        self._intake = {}
        self._bindings = {}
        self._active = {}

    def resolve(self, binding):
        if binding not in self._bindings:
            self._bindings[binding] = resolve_concept(self.view, binding)
        return self._bindings[binding]

    def path(self, start, relations, *, repeat, max_rows=4096, max_edges=65536):
        if any(type(value) is not int or value < 1 for value in (max_rows, max_edges)):
            raise ValueError("concept path budgets must be positive integers")
        return traverse(self, start, relations, repeat, max_rows, max_edges)

    def row(self, subject, relation):
        return tuple(target for target in self.view.row(subject, relation) if self.sources(subject, relation, target))

    def usable_node(self, identity):
        if identity < LOCAL_ID_START:
            return True
        if identity not in self._active:
            name = self.view.db.execute("SELECT name FROM entities WHERE id=?", (identity,)).fetchone()
            registered = name is not None and name[0].startswith(PREFIX + '["identity",')
            self._active[identity] = not registered or identity in self.view.row(identity, ACTIVE)
        return self._active[identity]

    def sources(self, subject, relation, target):
        address = subject, relation, target
        if address in self._evidence:
            return self._evidence[address]
        if not self.usable_node(subject) or not self.usable_node(target):
            self._evidence[address] = ()
            return ()
        sources = set(self.view.sources(*address))
        records = self.view.db.execute(
            """SELECT source,version FROM graph_sources
               WHERE subject=? AND relation=? AND target=? AND present=1""", address,
        )
        for source, version in records:
            if version not in self._intake:
                payload, = self.view.db.execute("SELECT payload FROM graph_events WHERE version=?", (version,)).fetchone()
                value = json.loads(MutableGraph.event_payload(payload)).get("metadata", {}).get("concept_intake")
                self._intake[version] = value
            intake = self._intake[version]
            if intake is None:
                continue
            intent = intake["request"]
            bindings = [Binding(**intent[field]) for field in ("subject", "target")]
            confirmation = intent.get("confirmation")
            if confirmation is None:
                left, right = (self.resolve(item) for item in bindings)
            else:
                left, right = (confirmed_binding(self.view, binding, confirmation[field])
                               for field, binding in zip(("subject", "target"), bindings, strict=True))
            if (left["concept"], right["concept"]) != (subject, target):
                sources.discard(source)
        result = tuple(sorted(sources))
        self._evidence[address] = result
        return result


def concept_label(name):
    if name and name.startswith(PREFIX):
        record = json.loads(name[len(PREFIX):])
        if len(record) == 2 and record[0] == "identity":
            return record[1]
    return name
