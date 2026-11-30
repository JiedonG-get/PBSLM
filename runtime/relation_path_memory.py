"""Versioned relation induction and confirmed exceptions over a fixed bound graph."""

from dataclasses import asdict
from hashlib import sha256
import json
import re

from models.graph_codes import GraphCodes
from models.relation_paths import RelationPaths
from runtime.online_learning import Feedback


def _encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def relation_slot(subject, *, exception=False):
    return f"{'exception' if exception else 'observation'}:{subject}"


def edge_slot(subject, relation):
    return f"edge:{subject}:{relation}"


class _GraphOverlay:
    def __init__(self, base, edges, evidence=None):
        self.base = base
        self.edges = edges
        self.evidence = evidence

    def get(self, key, default):
        if key not in self.edges:
            return self.base.get(key, default)
        values, record = self.edges[key]
        if self.evidence is not None:
            self.evidence[record.event_id] = {"event_id": record.event_id, "source": record.source}
        return values


def wikidata_id(name):
    if isinstance(name, str) and re.fullmatch(r"Q[1-9][0-9]{0,9}", name):
        value = int(name[1:])
        if value < 1 << 32:
            return value
    return None


class RelationPathMemory:
    """Rebuild the consistent program set from active, reversible observations."""

    def __init__(self, graph, bindings, relations, *, maximum_length=2):
        self._relations = tuple(relations)
        self._maximum_length = maximum_length
        if isinstance(graph, GraphCodes):
            if bindings is not None or not graph.exact_membership:
                raise ValueError("mapped relation induction requires exact Wikidata IDs")
            self._graph, self._names, self._bindings = graph, None, None
            files = graph.manifest["files"]
            keys_sha256 = (graph.manifest["key_paging"]["original_key_sha256"] if graph.packed is not None
                           else files["keys.u64"]["sha256"])
            offsets_sha256 = (graph.manifest["original_offsets_sha256"] if "offsets.sparse" in files
                              else files["offsets.u32"]["sha256"])
            tails_sha256 = (graph.manifest["tail_paging"]["original_tail_sha256"] if "tails.pages" in files
                            else files["tails.u32"]["sha256"])
            identity = sha256(_encode(("pbslm.wikidata_relation_path_memory.v1", self._relations, maximum_length,
                                       keys_sha256, offsets_sha256, tails_sha256)))
        else:
            self._graph = {key: tuple(sorted(set(values))) for key, values in graph.items()}
            self._bindings = tuple(bindings)
            self._names = {name: index for index, name in enumerate(self._bindings)}
            if len(self._names) != len(self._bindings):
                raise ValueError("entity bindings must be unique")
            identity = sha256(_encode(("pbslm.relation_path_memory.v1", self._bindings,
                                       self._relations, maximum_length)))
            for (subject, predicate), values in sorted(self._graph.items()):
                identity.update(_encode((subject, predicate, values)))
        self.fingerprint = identity.hexdigest()
        self.fit(())

    def _name_id(self, name):
        if self._names is None:
            return wikidata_id(name)
        return self._names.get(name) if isinstance(name, str) else None

    def checkpoint(self):
        return _encode([asdict(record) for record in self._records])

    def restore(self, raw):
        records = json.loads(raw)
        if not isinstance(records, list):
            raise ValueError("relation snapshot must contain feedback records")
        self.fit(tuple(Feedback(**record) for record in records))

    def fit(self, records):
        paths = RelationPaths(self._relations, maximum_length=self._maximum_length)
        exceptions = {}
        edges = {}
        observations = []
        records = tuple(records)
        for item in records:
            subject = self._name_id(item.question)
            if subject is None:
                raise ValueError("relation feedback has an unknown subject")
            is_exception = item.slot == relation_slot(item.question, exception=True)
            prefix = f"edge:{item.question}:"
            relation = None
            if item.slot.startswith(prefix):
                raw_relation = item.slot.removeprefix(prefix)
                relation = next((entry for entry in self._relations if str(entry) == raw_relation), None)
                if relation is None:
                    raise ValueError("graph feedback predicate is outside the declared path vocabulary")
            elif not is_exception and item.slot != relation_slot(item.question):
                raise ValueError("relation feedback slot differs from the named subject")
            targets = json.loads(item.answer)
            if not isinstance(targets, list):
                raise ValueError("relation feedback requires a list of bound entities")
            values = frozenset(self._name_id(name) for name in targets)
            if None in values:
                raise ValueError("relation feedback requires a list of bound entities")
            if relation is not None:
                edges[subject, relation] = (values, item)
            elif is_exception:
                exceptions[subject] = (values, item)
            else:
                observations.append((subject, values, item))
        graph = _GraphOverlay(self._graph, edges)
        for subject, values, _ in observations:
            paths.observe(graph, subject, values)
        self._paths, self._exceptions, self._edges = paths, exceptions, edges
        self._observations = tuple(item for _, _, item in observations)
        self._records = records
        return {"observations": len(observations), "consistent_programs": len(paths.candidates),
                "exception_slots": len(exceptions), "edge_slots": len(edges), "gradient_steps": 0,
                "snapshot_bytes": len(self.checkpoint())}

    def generate_for(self, question, messages, *, max_new_tokens):
        subject = self._name_id(question)
        if subject in self._exceptions:
            values, record = self._exceptions[subject]
            evidence = [{"event_id": record.event_id, "source": record.source}]
            reason = "confirmed_exception"
        elif subject is not None and self._observations:
            updates = {}
            values = self._paths.answer(_GraphOverlay(self._graph, self._edges, updates), subject)
            evidence = [{"event_id": record.event_id, "source": record.source} for record in self._observations]
            evidence.extend(updates.values())
            reason = "program_consensus" if values else "no_grounded_consensus"
        else:
            values, evidence, reason = None, [], "unknown_subject_or_untrained_program"
        entities = sorted(f"Q{value}" if self._bindings is None else self._bindings[value]
                          for value in (values or ()))
        return ", ".join(entities) or "不确定", {
            "entities": entities, "reason": reason, "evidence": evidence,
            "consistent_programs": len(self._paths.candidates),
        }
