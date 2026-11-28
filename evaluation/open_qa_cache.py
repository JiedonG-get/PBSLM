"""Share retrieval work across readers while binding the cache to fixed corpus bytes."""

from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
import json
import sqlite3
from threading import local
from time import perf_counter

from runtime.open_qa import LexicalKnowledge


class RetrievalCache:
    def __init__(self, path, signature):
        self.database = sqlite3.connect(path)
        try:
            with self.database:
                self.database.execute("CREATE TABLE IF NOT EXISTS metadata(signature TEXT PRIMARY KEY)")
                self.database.execute("CREATE TABLE IF NOT EXISTS evidence(question TEXT PRIMARY KEY, passages TEXT NOT NULL)")
                stored = self.database.execute("SELECT signature FROM metadata").fetchone()
                encoded = json.dumps(signature, sort_keys=True)
                if stored is None:
                    self.database.execute("INSERT INTO metadata VALUES (?)", (encoded,))
                elif stored[0] != encoded:
                    raise ValueError("retrieval cache belongs to a different corpus or policy")
        except BaseException:
            self.database.close()
            raise

    def retrieve(self, knowledge, question, limit, *, rerank=False, focused=False):
        passages = self.lookup(knowledge, question)
        if passages is not None:
            return passages, True
        passages = knowledge.retrieve(question, limit, rerank=rerank, focused=focused)
        self.store(question, passages)
        return passages, False

    def lookup(self, knowledge, question):
        row = self.database.execute("SELECT passages FROM evidence WHERE question=?", (question,)).fetchone()
        return knowledge.passages_by_id(json.loads(row[0])) if row is not None else None

    def store(self, question, passages):
        encoded = json.dumps([(passage["id"], passage["score"]) for passage in passages], separators=(",", ":"))
        self.database.execute("INSERT OR IGNORE INTO evidence VALUES (?,?)", (question, encoded))

    def commit(self):
        self.database.commit()

    def close(self):
        with closing(self.database):
            self.commit()


class RetrievalWorkers:
    """Prefetch one bounded batch through separate read-only SQLite connections."""

    def __init__(self, knowledge, count):
        self.knowledge = knowledge
        self._local = local()
        self._connections = []
        self._pool = ThreadPoolExecutor(max_workers=count) if count > 1 else None

    def _retrieve(self, question, limit, rerank, focused):
        started = perf_counter()
        connection = self.knowledge
        if self._pool is not None:
            if not hasattr(self._local, "knowledge"):
                self._local.knowledge = LexicalKnowledge(self.knowledge.path)
                self._connections.append(self._local.knowledge)
            connection = self._local.knowledge
        return connection.retrieve(question, limit, rerank=rerank, focused=focused), perf_counter() - started

    def batch(self, items, cache, limit, *, rerank=False, focused=False):
        requests = []
        for item in items:
            question = item["question"]
            began = perf_counter()
            cached = cache.lookup(self.knowledge, question) if cache else None
            duration = perf_counter() - began
            if cached is not None:
                requests.append((question, cached, duration, None))
            else:
                request = self._pool.submit(self._retrieve, question, limit, rerank, focused) if self._pool else None
                requests.append((question, None, duration, request))
        for question, passages, duration, request in requests:
            reused = passages is not None
            if not reused:
                passages, elapsed = request.result() if request else self._retrieve(question, limit, rerank, focused)
                duration += elapsed
                if cache:
                    cache.store(question, passages)
            yield passages, duration, reused

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
        for connection in self._connections:
            connection.close()
