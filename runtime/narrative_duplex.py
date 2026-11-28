"""Compose interpreted relationships while input and acknowledged speech keep advancing."""

from dataclasses import replace
import re

from runtime.coded_duplex import CodedDuplexEngine, Position
from runtime.duplex_tokens import LISTEN, REVISE


class NarrativeDuplexEngine(CodedDuplexEngine):
    def _plan(self, cursor, question, *, correction=False):
        answer, metrics = self.ledger.generate([], question=question, expected_version=self.ledger.version)
        known = answer != "不确定"
        if cursor.language == "zh":
            text = f"记录中的位置是 {answer}。" if known else "这项位置记录目前不确定。"
            if correction:
                text = f"更正为 {answer}。" if known else "更正，这项位置不确定。"
        else:
            text = f"The recorded location is {answer}." if known else "The requested location is currently unknown."
            if correction:
                text = f"Correction, {answer}." if known else "Correction, the location is unknown."
        planned = replace(cursor, state=Position(cursor.state.position + 1), question=question,
                          value=answer if known else None, address=None,
                          words=tuple(re.findall(r"\s*\S+", text)), offset=0,
                          knowledge_version=self.ledger.version, paused=False)
        with self._lock:
            self._current = planned
        self.trace.append({"kind": "grounded_plan", "answer": answer, "evidence": metrics.get("evidence", ()),
                           "knowledge_version": self.ledger.version})
        return planned

    def feedback_committed(self, cursor, receipt):
        if cursor.question is None or receipt["replayed"]:
            return replace(cursor, knowledge_version=self.ledger.version), LISTEN
        answer, _ = self.ledger.generate([], question=cursor.question, expected_version=self.ledger.version)
        current = answer if answer != "不确定" else None
        if current != cursor.value:
            planned = self._plan(cursor, cursor.question, correction=True)
            return replace(planned, paused=cursor.paused), LISTEN if cursor.paused else REVISE
        return replace(cursor, knowledge_version=self.ledger.version), LISTEN
