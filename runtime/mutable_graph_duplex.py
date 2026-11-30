"""Connect confirmed graph changes to the input-priority duplex scheduler."""

import json
from threading import RLock

from runtime.concept_memory import concept_label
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
        records = json.loads(feedback.answer)
        with self._lock:
            self.require_current()
            if feedback.slot == "concept":
                if not isinstance(records, dict) or records.get("operation") not in (
                        "register_concept", "ingest_concept_fact", "confirm_concept_fact", "withdraw_concept_support",
                        "correct_concept_alias"):
                    raise ValueError("concept feedback requires registration or contextual fact intake")
                outcome = dispatch(self._graph, {**records, "token": feedback.event_id, "source": feedback.source})
                if outcome.get("status") in ("deferred", "revision_changed"):
                    return {"version": self._version, "replayed": False, "deferred": True, "resolution": outcome}
                receipt = outcome.get("receipt", outcome)
            elif feedback.slot == "graph" and isinstance(records, list):
                edits = [Edit(source=feedback.source, **record) for record in records]
                receipt = self._graph.apply(feedback.event_id, edits)
            else:
                raise ValueError("graph feedback requires a list of explicit edge edits")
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
            if isinstance(query, dict) and "binding" in query:
                association = "programs" in query or "alphabet" in query
                operation = "concept_associate" if association else "concept_path"
                expected_fields = {"binding", "relations", "repeat"}
                if association:
                    expected_fields = {"binding", "programs", "alphabet", "examples", "maximum_length",
                                       "functional_relations", "max_rows", "max_edges"}
                if set(query) - expected_fields:
                    raise ValueError("query contains fields outside the selected concept operation")
                result = dispatch(self._graph, {**query, "operation": operation})
                if result["version"] != self._version:
                    raise RuntimeError("graph changed during concept inference")
                target = result["target"]
                answer = "不确定"
                if target is not None:
                    answer = concept_label(self._graph.entity_name(target)) or f"Q{target}"
                return answer, {"evidence": result.get("evidence", result.get("alternatives", ())),
                                "resolution": result["binding"]}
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
