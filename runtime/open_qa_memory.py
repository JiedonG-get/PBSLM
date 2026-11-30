"""Versioned confirmed natural-language evidence on a frozen small question reader."""

import hashlib
import json
import re
import sqlite3
import unicodedata

from runtime.online_learning import OnlineLearningSession
from runtime.open_qa import STOP_WORDS, fts_expression, normalized
from models.duplex_lm import file_sha256


def question_key(question):
    return " ".join(unicodedata.normalize("NFC", question).casefold().split())


class OpenQAMemory:
    """Apply the shared transactional feedback journal to natural-language evidence."""

    def __init__(self, knowledge, reader, reader_sha256, *, threshold=.99, minimum_agreement=1,
                 top_k=10, scoped=False):
        if not 0 <= threshold <= 2 or minimum_agreement < 1 or top_k < 1:
            raise ValueError("invalid selective question-answering configuration")
        self.knowledge, self.reader = knowledge, reader
        self.threshold = threshold
        self.minimum_agreement = minimum_agreement
        self.top_k = top_k
        self.scoped = scoped
        self.records = []
        self._index = None
        identity = f"pbslm.open_qa_memory.v1:{reader_sha256}:{file_sha256(knowledge.path)}:{threshold}:{minimum_agreement}:{top_k}"
        if self.scoped:
            identity += ":question_scope_v1"
        self.fingerprint = hashlib.sha256(identity.encode()).hexdigest()
        self.restore(b"[]")

    def checkpoint(self):
        return json.dumps(self.records, ensure_ascii=False, separators=(",", ":")).encode()

    def restore(self, raw):
        records = json.loads(raw)
        if not isinstance(records, list):
            raise ValueError("evidence checkpoint must contain records")
        index = sqlite3.connect(":memory:", check_same_thread=False)
        fields = {"id", "slot", "text", "source", "question"} if self.scoped else {"id", "slot", "text", "source"}
        try:
            index.execute("CREATE VIRTUAL TABLE evidence USING fts5(text,tokenize='porter unicode61')")
            for row, record in enumerate(records, start=1):
                if (not isinstance(record, dict) or set(record) != fields
                        or any(not isinstance(value, str) or not value.strip() for value in record.values())):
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
        compiled = [{"id": item.event_id, "slot": item.slot, "text": item.answer, "source": item.source,
                     **({"question": question_key(item.question)} if self.scoped else {})} for item in records]
        self.restore(json.dumps(compiled).encode())
        return {"confirmed_documents": len(compiled), "snapshot_bytes": len(self.checkpoint()),
                "gradient_steps": 0, "language_interpretation": "small learned extractive reader"}

    def close(self):
        self._index.close()

    def _evidence_passage(self, identity, score):
        record = self.records[identity - 1]
        return {"id": -identity, "text": record["text"], "title": record["slot"],
                "source": record["source"], "score": score, "event_id": record["id"]}

    def _confirmed(self, question):
        if self.scoped:
            scope = question_key(question)
            return [self._evidence_passage(identity, 0.)
                    for identity, record in enumerate(self.records, 1) if record["question"] == scope]
        terms = tuple(dict.fromkeys(word.lower() for word in re.findall(r"\w+", question)
                                    if word.lower() not in STOP_WORDS and len(word) > 1))[:24]
        confirmed = []
        if terms:
            rows = self._index.execute("SELECT rowid,bm25(evidence) FROM evidence WHERE evidence MATCH ? "
                                        "ORDER BY bm25(evidence) LIMIT ?", (fts_expression(terms), self.top_k)).fetchall()
            confirmed = [self._evidence_passage(identity, score) for identity, score in rows]
        return confirmed

    def generate_for(self, question, messages, *, max_new_tokens):
        confirmed = self._confirmed(question)
        scoped = self.scoped and bool(confirmed)
        passages = [] if scoped else self.knowledge.retrieve(question, self.top_k)
        contested = False
        if scoped and len(confirmed) > 1:
            # Read each explicit source independently. Missing or discordant
            # readings cannot be hidden by a confident span in a different source.
            if len(confirmed) > self.top_k:
                predictions = []
            else:
                predictions = [self.reader.answer(question, [passage]) for passage in confirmed]
            reading = {normalized(item["answer"]) if item["answer"] and item["confidence"] >= self.threshold else ""
                       for item in predictions}
            contested = len(reading) != 1 or "" in reading
        prediction = ({"answer": None, "confidence": 0., "agreement": 0, "evidence": []}
                      if contested else self.reader.answer(question, [*confirmed, *passages]))
        accepted = (not contested and prediction["confidence"] >= self.threshold
                    and prediction["agreement"] >= self.minimum_agreement)
        answer = prediction["answer"] if accepted else None
        ids = {passage["id"]: passage["event_id"] for passage in confirmed}
        evidence = [{**item, **({"event_id": ids[item["passage_id"]]} if item.get("passage_id") in ids else {})}
                    for item in prediction["evidence"]]
        return answer or "不确定", {"evidence": evidence, "confidence": prediction["confidence"],
                                   "agreement": prediction["agreement"], "confirmed_candidates": len(confirmed),
                                   "retrieved_candidates": len(passages), "candidate_answer": prediction["answer"],
                                   "scoped_evidence": scoped, "contested_evidence": contested}


def open_evidence_session(adapter, database, *, capacity=256):
    return OnlineLearningSession(adapter, database, capacity=capacity)
