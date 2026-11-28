"""Bind graph entities to names and flag collisions anywhere in the alias source."""

import argparse
from contextlib import closing
import gzip
import json
from pathlib import Path
import shutil
import sqlite3
import tarfile
import tempfile

from models.file_hash import file_sha256
from runtime.graph_questions import RELATIONS, binding


SOURCE_SHA256 = "0330f580c9f7a57cbad949ac380835fdd2a2e14d96cc0f13fc435401d6b463a8"


def alias_rows(path):
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            if member.name == "wikidata5m_entity.txt" and member.isfile():
                with archive.extractfile(member) as stream:
                    for line in stream:
                        identity, *names = line.decode("utf-8").rstrip("\r\n").split("\t")
                        nonempty = [name.strip() for name in names if name.strip()]
                        if nonempty:
                            yield int(identity[1:]), nonempty
                return
    raise ValueError("expected Wikidata5M entity names")


def compile_aliases(triples, source, output):
    if file_sha256(source) != SOURCE_SHA256:
        raise ValueError("unrecognized Wikidata5M alias source")
    subjects, entities = set(), set()
    with gzip.open(triples, "rt", encoding="utf-8") as stream:
        for line in stream:
            subject, relation, target = line.split()
            if int(relation[1:]) in RELATIONS:
                identity = int(subject[1:])
                subjects.add(identity)
                entities.update((identity, int(target[1:])))
    aliases, labels = {}, {}
    for entity, names in alias_rows(source):
        if entity in entities:
            labels[entity] = names[0]
        if entity in subjects:
            for name in names:
                key = binding(name)
                aliases[key] = entity if aliases.get(key, entity) == entity else 0
    # Search the entire alias dataset for homonyms, including entities outside
    # the deployed graph. Only selected aliases are kept in deployment.
    for entity, names in alias_rows(source):
        if entity not in subjects:
            for name in names:
                key = binding(name)
                if aliases.get(key):
                    aliases[key] = 0
    graph_hash = file_sha256(triples)
    if output.exists():
        raise FileExistsError(output)
    if shutil.disk_usage(output.parent).free < 10 * (1 << 30) + 100_000_000:
        raise RuntimeError("insufficient available disk for the bounded name bank")
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".aliases-") as staging:
        database = Path(staging) / "aliases.sqlite3"
        with closing(sqlite3.connect(database)) as connection, connection:
            connection.executescript(
                "CREATE TABLE aliases(name TEXT PRIMARY KEY,entity INTEGER NOT NULL) WITHOUT ROWID;"
                "CREATE TABLE labels(entity INTEGER PRIMARY KEY,name TEXT NOT NULL);"
                "CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL) WITHOUT ROWID;"
            )
            connection.executemany("INSERT INTO aliases VALUES (?,?)", sorted(aliases.items()))
            connection.executemany("INSERT INTO labels VALUES (?,?)", sorted(labels.items()))
            connection.execute("INSERT INTO metadata VALUES ('graph_source_sha256',?)", (graph_hash,))
            if connection.execute("PRAGMA quick_check").fetchone() != ("ok",):
                raise ValueError("name bank is not a valid SQLite database")
        output.hardlink_to(database)
    return {"named_subject_candidates": len(subjects), "labelled_entities": len(labels), "aliases": len(aliases),
            "ambiguous_aliases": sum(value == 0 for value in aliases.values()), "bytes": output.stat().st_size,
            "alias_source_sha256": SOURCE_SHA256, "graph_source_sha256": graph_hash,
            "sha256": file_sha256(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--triples", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(compile_aliases(args.triples, args.source, args.output), indent=2))


if __name__ == "__main__":
    main()
