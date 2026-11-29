"""Revise grounded answers while input and acknowledged speech keep advancing."""

from dataclasses import replace
import re

from runtime.coded_duplex import CodedDuplexEngine, Position
from runtime.duplex_tokens import LISTEN, REVISE


class GroundedDuplexEngine(CodedDuplexEngine):
    def describe(self, answer, language, *, correction):
        if language == "zh":
            if correction:
                return f"更正为 {answer}。" if answer is not None else "更正，证据不足。"
            return f"答案是 {answer}。" if answer is not None else "证据不足，无法作答。"
        if correction:
            return f"Correction, {answer}." if answer is not None else "Correction, the answer is unknown."
        return f"The answer is {answer}." if answer is not None else "The requested answer is currently unknown."

    def _plan(self, cursor, question, *, correction=False):
        answer, metrics = self.ledger.generate([], question=question, expected_version=self.ledger.version)
        value = answer if answer != "不确定" else None
        return self._render_answer(cursor, question, value, metrics, correction=correction)

    def _render_answer(self, cursor, question, value, metrics, *, correction):
        text = self.describe(value, cursor.language, correction=correction)
        planned = replace(cursor, state=Position(cursor.state.position + 1), question=question,
                          value=value, address=None,
                          words=tuple(re.findall(r"\s*\S+", text)), offset=0,
                          knowledge_version=self.ledger.version, paused=False)
        with self._lock:
            self._current = planned
        self.trace.append({"kind": "grounded_plan", "answer": value if value is not None else "不确定",
                           "evidence": metrics.get("evidence", ()),
                           "knowledge_version": self.ledger.version})
        return planned

    def feedback_committed(self, cursor, receipt):
        if cursor.question is None or receipt.get("deferred") or receipt["replayed"]:
            return replace(cursor, knowledge_version=self.ledger.version), LISTEN
        answer, metrics = self.ledger.generate([], question=cursor.question, expected_version=self.ledger.version)
        current = answer if answer != "不确定" else None
        if current != cursor.value:
            planned = self._render_answer(cursor, cursor.question, current, metrics, correction=True)
            return replace(planned, paused=cursor.paused), LISTEN if cursor.paused else REVISE
        return replace(cursor, knowledge_version=self.ledger.version), LISTEN


class NarrativeDuplexEngine(GroundedDuplexEngine):
    def describe(self, answer, language, *, correction):
        if language == "zh":
            if correction:
                return f"更正为 {answer}。" if answer is not None else "更正，这项位置不确定。"
            return f"记录中的位置是 {answer}。" if answer is not None else "这项位置记录目前不确定。"
        if correction:
            return f"Correction, {answer}." if answer is not None else "Correction, the location is unknown."
        return f"The recorded location is {answer}." if answer is not None else "The requested location is currently unknown."
