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

    def __post_init__(self):
        for value in self.edge:
            checked_id(value)
        if not self.sources or not all(isinstance(source, str) and source for source in self.sources):
            raise ValueError("a fact needs a source")
        if not isfinite(self.support) or not 0 <= self.support <= 1:
            raise ValueError("fact support must be between zero and one")

    @property
    def edge(self):
        return self.subject, self.relation, self.target


@dataclass(frozen=True)
class WorkingSet:
    version: object
    facts: tuple[Fact, ...]
    fields: tuple[tuple[str, str, str], ...]
    complete: bool


def read_facts(graph, addresses, *, max_facts=16, max_addresses=64, max_targets=4096, scores=None, field_name=None):
    """Read current facts and witnesses. Report omissions before using the working set."""
    if any(type(limit) is not int or limit < 1 for limit in (max_facts, max_addresses, max_targets)):
        raise ValueError("fact, address and scan budgets must be positive")
    scores = {} if scores is None else scores
    if field_name is None:
        def field_name(snapshot, identity):
            if hasattr(snapshot, "label"):
                return snapshot.label(identity)
            row = snapshot.db.execute("SELECT name FROM entities WHERE id=?", (identity,)).fetchone()
            return concept_label(row[0]) if row else str(identity)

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
                facts.append(Fact(*edge, sources, scores.get(edge, 1.)))
                fields.append(tuple(field_name(snapshot, identity) for identity in edge))
            if not complete:
                break
        return WorkingSet(snapshot.version, tuple(facts), tuple(fields), complete)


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
        signature = snapshot.fields, tuple(fact.support for fact in snapshot.facts)
        if signature in self.cache:
            self.cache.move_to_end(signature)
            return self.cache[signature]
        device = self.model.tokens.weight.device
        width = self.model.field_width
        fields = [[self.encode_field(value) for value in fields] for fields in snapshot.fields]
        values = torch.tensor(fields, dtype=torch.long, device=device).reshape(1, len(fields), 3, width)
        support = torch.tensor([[fact.support for fact in snapshot.facts]], device=device)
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
        return TokenProposal(int(logits[0, -1].argmax()), self.state.position, self.snapshot.version, self.serial)

    def commit(self, proposal, *, current_revision):
        if (proposal.serial != self.serial or proposal.revision != current_revision or self.snapshot is None
                or current_revision != self.snapshot.version or proposal.text_position != self.state.position):
            return False
        self.push([proposal.token])
        return True
