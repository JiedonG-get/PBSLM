"""Build a bounded, versioned working set over the exact concept graph."""

from collections import OrderedDict
from dataclasses import dataclass
from math import isfinite

import torch

from runtime.concept_memory import ConceptEvidenceView, concept_label
from runtime.mutable_graph import checked_id


@dataclass(frozen=True)
class Fact:
    subject: int
    relation: int
    target: int
    sources: tuple[str, ...]
    support: float = 1.
    relevance: float = 1.

    def __post_init__(self):
        for value in self.edge:
            checked_id(value)
        if not self.sources or not all(isinstance(source, str) and source for source in self.sources):
            raise ValueError("a fact needs a source")
        if any(not isfinite(value) or not 0 <= value <= 1 for value in (self.support, self.relevance)):
            raise ValueError("fact support and relevance must be between zero and one")

    @property
    def edge(self):
        return self.subject, self.relation, self.target

    @property
    def attention_prior(self):
        return self.support * self.relevance


@dataclass(frozen=True)
class WorkingSet:
    version: object
    facts: tuple[Fact, ...]
    fields: tuple[tuple[str, str, str], ...]
    complete: bool


def snapshot_label(snapshot, identity):
    if hasattr(snapshot, "label"):
        return snapshot.label(identity)
    row = snapshot.db.execute("SELECT name FROM entities WHERE id=?", (identity,)).fetchone()
    return concept_label(row[0]) if row else str(identity)


def read_facts(graph, addresses, *, max_facts=16, max_addresses=64, max_targets=4096, scores=None, field_name=None,
               focus=None):
    """Read current facts and witnesses. Report omissions before using the working set."""
    if any(type(limit) is not int or limit < 1 for limit in (max_facts, max_addresses, max_targets)):
        raise ValueError("fact, address and scan budgets must be positive")
    scores = {} if scores is None else scores
    field_name = field_name or snapshot_label

    facts, fields = [], []
    complete = True
    inspected = 0
    with graph.snapshot() as snapshot:
        view = ConceptEvidenceView(snapshot) if hasattr(snapshot, "db") else snapshot
        seen = set()
        for subject, relation in addresses:
            address = subject, relation
            if address in seen:
                continue
            if len(seen) == max_addresses:
                complete = False
                break
            seen.add(address)
            targets = snapshot.targets(subject, relation)
            for target in targets:
                if inspected == max_targets:
                    complete = False
                    break
                inspected += 1
                edge = subject, relation, target
                sources = view.sources(*edge)
                if not sources:
                    continue
                if len(facts) == max_facts:
                    complete = False
                    break
                relevance = .01 if focus is not None and address != focus else 1.
                facts.append(Fact(*edge, sources, scores.get(edge, 1.), relevance))
                fields.append(tuple(field_name(snapshot, identity) for identity in edge))
            if not complete:
                break
        return WorkingSet(snapshot.version, tuple(facts), tuple(fields), complete)


def fact_page(graph, subject, relation, *, after=0, limit=64, scan_limit=2048):
    """List every usable fact at an address over bounded, revision-stamped pages."""
    if type(after) is not int or after < 0 or any(type(n) is not int or n < 1 for n in (limit, scan_limit)):
        raise ValueError("provide a valid cursor and positive page and scan limits")
    with graph.snapshot() as snapshot:
        view = ConceptEvidenceView(snapshot) if hasattr(snapshot, "db") else snapshot
        facts = []
        cursor = after
        targets = snapshot.targets(subject, relation, after=after)
        more = False
        for index, target in enumerate(targets):
            if index == scan_limit or len(facts) == limit:
                more = True
                break
            cursor = target
            edge = subject, relation, target
            if source := view.sources(*edge):
                facts.append({"edge": edge, "sources": source})
        return {"version": snapshot.version, "facts": facts, "next_after": cursor if more else None}


def read_unique_path(graph, start, relations, *, scan_limit=4096, field_name=None):
    """Return a functional path and its ordered evidence from one pinned snapshot."""
    subject = checked_id(start)
    relations = tuple(checked_id(relation) for relation in relations)
    if not relations or len(relations) > 64 or type(scan_limit) is not int or scan_limit < 1:
        raise ValueError("provide one to 64 relations and a positive scan limit")
    field_name = field_name or snapshot_label
    facts, fields = [], []
    remaining = scan_limit
    with graph.snapshot() as snapshot:
        view = ConceptEvidenceView(snapshot) if hasattr(snapshot, "db") else snapshot
        for relation in relations:
            selected = None
            for target in snapshot.targets(subject, relation):
                if remaining == 0:
                    return "scan_budget_reached", WorkingSet(snapshot.version, (), (), False)
                remaining -= 1
                edge = subject, relation, target
                sources = view.sources(*edge)
                if not sources:
                    continue
                if selected is not None:
                    return "conflicting_evidence", WorkingSet(snapshot.version, (), (), True)
                selected = Fact(*edge, sources)
            if selected is None:
                return "insufficient_evidence", WorkingSet(snapshot.version, (), (), True)
            facts.append(selected)
            fields.append(tuple(field_name(snapshot, identity) for identity in selected.edge))
            subject = selected.target
        return "complete", WorkingSet(snapshot.version, tuple(facts), tuple(fields), True)


class KnowledgeCache:
    def __init__(self, model, encode_field, *, entries=8):
        if type(entries) is not int or entries < 1:
            raise ValueError("the working cache needs at least one entry")
        self.model = model
        self.encode_field = encode_field
        self.entries = entries
        self.cache = OrderedDict()

    @torch.inference_mode()
    def compile(self, snapshot):
        if not snapshot.complete:
            raise ValueError("expand the evidence budget before compiling an incomplete working set")
        # The tensors refer to logical fields. Sources and the revision travel with the caller's snapshot.
        prior = tuple(fact.attention_prior for fact in snapshot.facts)
        signature = snapshot.fields, prior
        if signature in self.cache:
            self.cache.move_to_end(signature)
            return self.cache[signature]
        device = self.model.tokens.weight.device
        width = self.model.field_width
        fields = [[self.encode_field(value) for value in fields] for fields in snapshot.fields]
        values = torch.tensor(fields, dtype=torch.long, device=device).reshape(1, len(fields), 3, width)
        support = torch.tensor([prior], device=device)
        valid = torch.ones(support.shape, dtype=torch.bool, device=device)
        result = self.model.compile(values, valid, support)
        self.cache[signature] = result
        if len(self.cache) > self.entries:
            self.cache.popitem(last=False)
        return result


@dataclass(frozen=True)
class TokenProposal:
    token: int
    text_position: int
    revision: object
    serial: int


class KnowledgeDecoder:
    """Retain text state while installing current knowledge for the next token."""

    def __init__(self, cache):
        self.cache = cache
        self.model = cache.model
        self.state = None
        self.hidden = None
        self.snapshot = None
        self.memory = None
        self.serial = 0

    @torch.inference_mode()
    def push(self, tokens):
        tensor = torch.tensor([tokens], dtype=torch.long, device=self.model.tokens.weight.device)
        self.hidden, self.state = self.model.encode(tensor, state=self.state, keep_state=True)
        self.hidden = self.hidden[:, -1:]
        self.serial += 1

    def refresh(self, snapshot):
        memory = self.cache.compile(snapshot)
        self.memory, self.snapshot = memory, snapshot
        self.serial += 1

    @torch.inference_mode()
    def propose(self):
        if self.hidden is None or self.snapshot is None:
            raise RuntimeError("provide a text prefix and working knowledge before decoding")
        logits = self.model.logits(self.hidden, self.memory)
        return self.proposal(int(logits[0, -1].argmax()))

    def proposal(self, token):
        return TokenProposal(token, self.state.position, self.snapshot.version, self.serial)

    def commit(self, proposal, *, current_revision):
        if (proposal.serial != self.serial or proposal.revision != current_revision or self.snapshot is None
                or current_revision != self.snapshot.version or proposal.text_position != self.state.position):
            return False
        self.push([proposal.token])
        return True


BYTE_END = 2
BYTE_OFFSET = 3
FIRST_FIELD_ACTION = 259
FIELD_ACTIONS = tuple(range(FIRST_FIELD_ACTION, FIRST_FIELD_ACTION + 3))


def byte_field(text, width):
    # This field supplies attention features. Copy actions read the original bytes.
    encoded = [value + BYTE_OFFSET for value in text.encode()[:width]]
    if not encoded:
        raise ValueError("a fact label cannot be empty")
    return encoded + [0] * (width - len(encoded))


@torch.inference_mode()
def generate_field_actions(graph, model, prompt, snapshot, emit, *, maximum=100, max_bytes=4096):
    """Generate byte tokens and preserve current evidence references for copied fields."""
    if not snapshot.complete:
        return {"status": "incomplete_evidence", "text": "", "version": snapshot.version}
    if type(max_bytes) is not int or max_bytes < 1:
        raise ValueError("max_bytes must be a positive integer")
    decoder = KnowledgeDecoder(KnowledgeCache(model, lambda value: byte_field(value, model.field_width)))
    prompt_ids = [1, *(value + BYTE_OFFSET for value in prompt.encode())]
    for start in range(0, len(prompt_ids), model.config.window):
        decoder.push(prompt_ids[start:start + model.config.window])
    decoder.refresh(snapshot)
    emitted = bytearray()
    evidence = []

    def response(status):
        return {"status": status, "text": emitted.decode(errors="replace"), "evidence": evidence,
                "version": snapshot.version, "bytes": len(emitted)}

    for _ in range(maximum):
        logits, scores = model.logits(decoder.hidden, decoder.memory, return_attention=True)
        token = int(logits[0, -1].argmax())
        proof = None
        if token in FIELD_ACTIONS:
            index = int(scores[0, -1].argmax())
            if index == len(snapshot.facts):
                with graph.revision_fence(snapshot.version) as valid:
                    return response("insufficient_evidence" if valid else "revision_changed")
            role = token - FIRST_FIELD_ACTION
            data = snapshot.fields[index][role].encode()
            fact = snapshot.facts[index]
            proof = {"edge": fact.edge, "sources": fact.sources, "field": role, "start_byte": len(emitted)}
        elif BYTE_OFFSET <= token < FIRST_FIELD_ACTION:
            data = bytes((token - BYTE_OFFSET,))
        else:
            data = b""
        if len(emitted) + len(data) > max_bytes:
            return response("byte_budget_reached")
        with graph.revision_fence(snapshot.version) as valid:
            if not valid or not decoder.commit(decoder.proposal(token), current_revision=snapshot.version):
                return response("revision_changed")
            if data:
                emitted.append(data[0])
                emit(data[0], snapshot.version, proof)
        if token == BYTE_END:
            return response("complete")
        for value in data[1:]:
            with graph.revision_fence(snapshot.version) as valid:
                if not valid:
                    if proof is not None:
                        evidence.append({**proof, "end_byte": len(emitted)})
                    return response("revision_changed")
                emitted.append(value)
                emit(value, snapshot.version, proof)
        if proof is not None:
            evidence.append({**proof, "end_byte": len(emitted)})
    return response("token_budget_reached")
