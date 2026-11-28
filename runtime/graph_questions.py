"""Resolve explicit relation questions through exact named-entity bindings."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3
import sys
import unicodedata

from models.graph_codes import GraphCodes
from models.relation_paths import RelationPaths


PATTERNS = tuple((re.compile(pattern, re.IGNORECASE), path) for pattern, path in (
    (r"(?:what|which)(?: city)? is the capital(?: city)? of (.+)", (36,)),
    (r"what is (.+?)(?:'s|’s) capital(?: city)?", (36,)),
    (r"where (?:was|were) (.+) born", (19,)),
    (r"(?:what|which) (?:city|place) (?:was|were) (.+) born in", (19,)),
    (r"(?:what|which) country (?:was|were) (.+) born in", (19, 17)),
    (r"in (?:what|which) country (?:was|were) (.+) born", (19, 17)),
    (r"(?:what|which) country is (.+?)(?: located| situated)? in", (17,)),
    (r"in (?:what|which) country is (.+?)(?: located| situated)?", (17,)),
    (r"(?:what|which) continent is (.+?)(?: located| situated)? in", (30,)),
    (r"in (?:what|which) continent is (.+?)(?: located| situated)?", (30,)),
    (r"who directed (.+)", (57,)),
    (r"who is the director of (.+)", (57,)),
    (r"who wrote the screenplay for (.+)", (58,)),
    (r"who (?:wrote|authored) (.+)", (50,)),
    (r"who is the author of (.+)", (50,)),
    (r"who composed (.+)", (86,)),
    (r"(?:what|which) currency is used in (.+)", (38,)),
    (r"(?:what|which) currency does (.+) use", (38,)),
    (r"(?:what|which) is the currency of (.+)", (38,)),
    (r"(?:what|which) is the official language of (.+)", (37,)),
))
RELATIONS = frozenset(relation for _, path in PATTERNS for relation in path)


def binding(name):
    return " ".join(unicodedata.normalize("NFC", name).casefold().split())


def interpret(question):
    phrase = question.strip().removesuffix("?").strip()
    for pattern, path in PATTERNS:
        match = pattern.fullmatch(phrase)
        if match:
            return binding(match[1]), path
    return None


def answer(graph, aliases, question, *, allow_alternate_names=False):
    query = interpret(question)
    if query is None:
        return None, "unsupported_question"
    name, path = query
    lookup = "SELECT aliases.entity,labels.name FROM aliases LEFT JOIN labels USING(entity) WHERE aliases.name=?"
    row = aliases.execute(lookup, (name,)).fetchone()
    if row is None and name.startswith("the "):
        name = name[4:]
        row = aliases.execute(lookup, (name,)).fetchone()
    if row is None:
        return None, "unbound_name"
    if row[0] == 0:
        return None, "ambiguous_name"
    if not allow_alternate_names and (row[1] is None or binding(row[1]) != name):
        return None, "unconfirmed_alternate_name"
    results = RelationPaths.execute(graph, row[0], path)
    if not results:
        return None, "missing_path"
    if len(results) > 1:
        return None, "multiple_targets"
    (target,) = results
    label = aliases.execute("SELECT name FROM labels WHERE entity=?", (target,)).fetchone()
    if label is None:
        return None, "unbound_answer"
    return label[0], "answered"


def open_aliases(path, graph):
    database = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        recorded = database.execute("SELECT value FROM metadata WHERE key='graph_source_sha256'").fetchone()
        if recorded != (graph.manifest["files"]["triples.tsv.gz"]["sha256"],):
            raise ValueError("name bindings belong to a different graph")
    except BaseException:
        database.close()
        raise
    return database


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--knowledge", type=Path, required=True)
    parser.add_argument("--aliases", type=Path, required=True)
    parser.add_argument("--allow-alternate-names", action="store_true")
    args = parser.parse_args()
    with GraphCodes(args.knowledge, packed_exact=True) as graph, closing(open_aliases(args.aliases, graph)) as aliases:
        for line in sys.stdin:
            question = line.strip()
            if question == "/quit":
                break
            if question:
                value, reason = answer(graph, aliases, question, allow_alternate_names=args.allow_alternate_names)
                print(json.dumps({"answer": value, "reason": reason}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
