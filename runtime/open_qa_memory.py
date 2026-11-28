"""Versioned confirmed natural-language evidence on a frozen small question reader."""

import hashlib
import json
import re
import sqlite3

from runtime.online_learning import OnlineLearningSession
from runtime.open_qa import STOP_WORDS
from models.duplex_lm import file_sha256


class OpenQAMemory:
    """Apply the shared transactional feedback journal to natural-language evidence."""

    def __init__(self, knowledge, reader, reader_sha256, *, threshold=.99, minimum_agreement=1, top_k=10):
        if not 0 <= threshold <= 2 or minimum_agreement < 1 or top_k < 1:
            raise ValueError("invalid selective question-answering configuration")
        self.knowledge, self.reader = knowledge, reader
        self.threshold = threshold
        self.minimum_agreement = minimum_agreement
        self.top_k = top_k
        self.records = []
        self._index = None
        identity = f"pbslm.open_qa_memory.v1:{reader_sha256}:{file_sha256(knowledge.path)}:{threshold}:{minimum_agreement}:{top_k}"
        self.fingerprint = hashlib.sha256(identity.encode()).hexdigest()
        self.restore(b"[]")

    def checkpoint(self):
        return json.dumps(self.records, ensure_ascii=False, separators=(",", ":")).encode()

    def restore(self, raw):
        records = json.loads(raw)
        if not isinstance(records, list):
            raise ValueError("evidence checkpoint must contain records")
        index = sqlite3.connect(":memory:", check_same_thread=False)
        try:
            index.execute("CREATE VIRTUAL TABLE evidence USING fts5(text,tokenize='porter unicode61')")
            for row, record in enumerate(records, start=1):
                if set(record) != {"id", "slot", "text", "source"} or any(not isinstance(value, str) or not value.strip() for value in record.values()):
                    raise ValueError("invalid confirmed evidence record")
                index.execute("INSERT INTO evidence(rowid,text) VALUES (?,?)", (row, record["text"]))
        except BaseException:
            index.close()
            raise
        old = self._index
        self._index, self.records = index, records
        if old is not None:
            old.close()

    def fit(self, records):
        compiled = [{"id": item.event_id, "slot": item.slot, "text": item.answer, "source": item.source} for item in records]
        self.restore(json.dumps(compiled).encode())
        return {"confirmed_documents": len(compiled), "snapshot_bytes": len(self.checkpoint()),
                "gradient_steps": 0, "language_interpretation": "small learned extractive reader"}

    def close(self):
        self._index.close()

    def generate_for(self, question, messages, *, max_new_tokens):
        passages = self.knowledge.retrieve(question, self.top_k)
        terms = list(dict.fromkeys(word.lower() for word in re.findall(r"\w+", question)
                                   if word.lower() not in STOP_WORDS and len(word) > 1))[:24]
        confirmed = []
        if terms:
            query = " OR ".join('"' + word + '"' for word in terms)
            rows = self._index.execute("SELECT rowid,bm25(evidence) FROM evidence WHERE evidence MATCH ? "
                                        "ORDER BY bm25(evidence) LIMIT ?", (query, self.top_k)).fetchall()
            for identity, score in rows:
                record = self.records[identity - 1]
                confirmed.append({"id": -identity, "text": record["text"], "title": record["slot"],
                                  "source": record["source"], "score": score, "event_id": record["id"]})
        prediction = self.reader.answer(question, [*confirmed, *passages])
        accepted = prediction["confidence"] >= self.threshold and prediction["agreement"] >= self.minimum_agreement
        answer = prediction["answer"] if accepted else None
        return answer or "不确定", {"evidence": prediction["evidence"], "confidence": prediction["confidence"],
                                   "agreement": prediction["agreement"], "confirmed_candidates": len(confirmed),
                                   "retrieved_candidates": len(passages), "candidate_answer": prediction["answer"]}


def open_evidence_session(adapter, database, *, capacity=256):
    return OnlineLearningSession(adapter, database, capacity=capacity)
