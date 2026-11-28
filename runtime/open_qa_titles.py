"""Resolve question phrases to titles in an immutable evidence corpus."""

from collections import Counter
from itertools import groupby
from math import log1p
from pathlib import Path
import re
import sqlite3


WORD = re.compile(r"[^\W_]+")


def title_key(text):
    return " ".join(WORD.findall(text.casefold()))


def merge_passages(first, second, limit):
    scores = {}
    for family in (first, second):
        for rank, passage in enumerate(family, 1):
            identity = passage["id"]
            score, _ = scores.get(identity, (0., passage))
            scores[identity] = score + 1 / (8 + rank), passage
    return [item for _, item in sorted(scores.values(), key=lambda pair: (-pair[0], pair[1]["id"]))[:limit]]


def compile_titles(knowledge, connection, corpus_sha256):
    connection.executescript(
        "CREATE TABLE titles(name TEXT, first INTEGER, last INTEGER, PRIMARY KEY(name,first)) WITHOUT ROWID;"
        "CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL) WITHOUT ROWID;"
    )
    documents = dict(knowledge.database.execute("SELECT id,title FROM documents"))
    partition = ("SELECT p.id,g.document FROM passages AS p JOIN passage_pages AS g ON p.page=g.id ORDER BY p.id"
                 if knowledge._paged else "SELECT id,document FROM passages ORDER BY id")
    count = 0
    for identity, rows in groupby(knowledge.database.execute(partition), key=lambda pair: pair[1]):
        first, _ = next(rows)
        last = first
        for position, _ in rows:
            if position != last + 1:
                raise ValueError("title lookup expects a contiguous range of passages per document")
            last = position
        name = title_key(documents[identity])
        if len(name) < 3 or len(name.split()) > 16:
            continue
        connection.execute("INSERT INTO titles VALUES (?,?,?)", (name, first, last))
        count += 1
    connection.execute("INSERT INTO metadata VALUES ('corpus_sha256',?)", (corpus_sha256,))
    connection.commit()
    return count


class TitleLookup:
    def __init__(self, path, corpus_sha256):
        self.connection = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
        try:
            identity = self.connection.execute("SELECT value FROM metadata WHERE key='corpus_sha256'").fetchone()
            if identity != (corpus_sha256,):
                raise ValueError("title index belongs to a different corpus")
        except BaseException:
            self.connection.close()
            raise

    def close(self):
        self.connection.close()

    def match(self, question, limit=6):
        words = title_key(question).split()[:48]
        options = {" ".join(words[start:start + size])
                   for start in range(len(words)) for size in range(1, min(16, len(words) - start) + 1)}
        if not options:
            return []
        placeholders = ",".join("?" for _ in options)
        found = self.connection.execute(f"SELECT name,first,last FROM titles WHERE name IN ({placeholders})", sorted(options))
        counts = Counter()
        choices = []
        for name, first, last in found:
            counts[name] += 1
            choices.append((name, first, last))
        choices.sort(key=lambda item: (-len(item[0].split()) / (1 + log1p(counts[item[0]])),
                                      -len(item[0]), item[1]))
        return choices[:limit]

    def passages(self, knowledge, question, limit=10):
        words = set(title_key(question).split())
        candidates = []
        for rank, (name, first, last) in enumerate(self.match(question), 1):
            need = words.difference(name.split())
            # Deterministic bounds keep very long documents from dominating the probe.
            ids = list(range(first, min(last + 1, first + 40)))
            entries = knowledge.passages_by_id((identity, 0.) for identity in ids)
            for position, item in enumerate(entries, 1):
                seen = set(title_key(item["text"]).split())
                relevance = len(need & seen) / max(1, len(need))
                candidates.append(((1 + relevance) / (rank * (4 + position) ** .2), item))
        return [item for _, item in sorted(candidates, key=lambda pair: (-pair[0], pair[1]["id"]))[:limit]]
