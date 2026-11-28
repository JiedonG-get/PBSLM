"""Versioned relation induction and confirmed exceptions over a fixed bound graph."""

from dataclasses import asdict
from hashlib import sha256
import json

from models.relation_paths import RelationPaths
from runtime.online_learning import Feedback


def _encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def relation_slot(subject, *, exception=False):
    return f"{'exception' if exception else 'observation'}:{subject}"


class RelationPathMemory:
    """Rebuild the consistent program set from active, reversible observations."""

    def __init__(self, graph, bindings, relations, *, maximum_length=2):
        self._graph = {key: tuple(sorted(set(values))) for key, values in graph.items()}
        self._bindings = tuple(bindings)
        self._names = {name: index for index, name in enumerate(self._bindings)}
        self._relations = tuple(relations)
        self._maximum_length = maximum_length
        if len(self._names) != len(self._bindings):
            raise ValueError("entity bindings must be unique")
        identity = sha256(_encode(("pbslm.relation_path_memory.v1", self._bindings,
                                  self._relations, maximum_length)))
        for (subject, predicate), values in sorted(self._graph.items()):
            identity.update(_encode((subject, predicate, values)))
        self.fingerprint = identity.hexdigest()
        self.fit(())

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
        observations = []
        records = tuple(records)
        for item in records:
            subject = self._names.get(item.question)
            if subject is None:
                raise ValueError("relation feedback has an unknown subject")
            is_exception = item.slot == relation_slot(item.question, exception=True)
            if not is_exception and item.slot != relation_slot(item.question):
                raise ValueError("relation feedback slot differs from the named subject")
            targets = json.loads(item.answer)
            if not isinstance(targets, list) or any(
                not isinstance(name, str) or name not in self._names for name in targets
            ):
                raise ValueError("relation feedback requires a list of bound entities")
            values = frozenset(self._names[name] for name in targets)
            if is_exception:
                exceptions[subject] = (values, item)
            else:
                paths.observe(self._graph, subject, values)
                observations.append(item)
        self._paths, self._exceptions, self._observations, self._records = paths, exceptions, observations, records
        return {"observations": len(observations), "consistent_programs": len(paths.candidates),
                "exception_slots": len(exceptions), "gradient_steps": 0,
                "snapshot_bytes": len(self.checkpoint())}

    def generate_for(self, question, messages, *, max_new_tokens):
        subject = self._names.get(question)
        if subject in self._exceptions:
            values, record = self._exceptions[subject]
            evidence = [{"event_id": record.event_id, "source": record.source}]
            reason = "confirmed_exception"
        elif subject is not None and self._observations:
            values = self._paths.answer(self._graph, subject)
            evidence = [{"event_id": record.event_id, "source": record.source} for record in self._observations]
            reason = "program_consensus" if values else "no_grounded_consensus"
        else:
            values, evidence, reason = None, [], "unknown_subject_or_untrained_program"
        entities = sorted(self._bindings[value] for value in values) if values else []
        return ", ".join(entities) or "不确定", {
            "entities": entities, "reason": reason, "evidence": evidence,
            "consistent_programs": len(self._paths.candidates),
        }
