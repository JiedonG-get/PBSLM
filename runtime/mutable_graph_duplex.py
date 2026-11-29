"""Connect confirmed graph changes to the input-priority duplex scheduler."""

import json
from threading import RLock

from runtime.mutable_graph import Edit, MutableGraph
from runtime.mutable_graph_cli import dispatch


class SessionGraph(MutableGraph):
    def connect(self):
        # The ledger serializes access across the scheduler and its owner.
        return super().connect(check_same_thread=False)


class MutableGraphLedger:
    adapter = None

    def __init__(self, path, **options):
        self._graph = SessionGraph(path, **options)
        self._version = self._graph.version(self._graph.db)
        self._lock = RLock()

    @property
    def version(self):
        return self._version

    def require_current(self):
        with self._lock:
            if self._graph.version(self._graph.db) != self._version:
                raise RuntimeError("graph changed through another handle; reopen the duplex session")

    def apply(self, feedback):
        if feedback.slot != "graph":
            raise ValueError("use the graph slot for confirmed edge edits")
        records = json.loads(feedback.answer)
        if not isinstance(records, list):
            raise ValueError("graph feedback requires a list of explicit edge edits")
        edits = [Edit(source=feedback.source, **record) for record in records]
        with self._lock:
            self.require_current()
            receipt = self._graph.apply(feedback.event_id, edits)
            if not receipt["replayed"]:
                self._version = receipt["version"]
            return receipt

    def revoke(self, token, *, target_id, source):
        # The duplex session accepts already-authorized explicit withdrawal events.
        with self._lock:
            self.require_current()
            receipt = self._graph.revoke(token, target_id)
            if not receipt["replayed"]:
                self._version = receipt["version"]
            return receipt

    def generate(self, messages, *, question, expected_version):
        with self._lock:
            self.require_current()
            if expected_version != self._version:
                raise RuntimeError("graph revision expired before inference")
            query = json.loads(question)
            if not isinstance(query, dict) or set(query) - {"start", "relations", "repeat", "transitive"}:
                raise ValueError("provide a structured graph question with start and relations")
            result = dispatch(self._graph, {**query, "operation": "reason", "shared_proofs": True, "remember": True})
            if result["version"] != self._version:
                raise RuntimeError("graph changed during inference")
            if not result["complete"] or not result["targets"]:
                return "不确定", {"evidence": {}}
            answer = ", ".join(self._graph.entity_name(target) or f"Q{target}" for target in result["targets"])
            return answer, {"evidence": {"targets": result["targets"], "nodes": result["proof_nodes"],
                                         "roots": result["proof_roots"]}}

    def close(self):
        with self._lock:
            self._graph.close()
