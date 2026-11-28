"""Share retrieval work across readers while binding the cache to fixed corpus bytes."""

from contextlib import closing
import json
import sqlite3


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
        row = self.database.execute("SELECT passages FROM evidence WHERE question=?", (question,)).fetchone()
        if row is not None:
            return knowledge.passages_by_id(json.loads(row[0])), True
        passages = knowledge.retrieve(question, limit, rerank=rerank, focused=focused)
        encoded = json.dumps([(passage["id"], passage["score"]) for passage in passages], separators=(",", ":"))
        self.database.execute("INSERT INTO evidence VALUES (?,?)", (question, encoded))
        return passages, False

    def commit(self):
        self.database.commit()

    def close(self):
        with closing(self.database):
            self.commit()
