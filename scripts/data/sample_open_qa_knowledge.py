"""Build a reproducible 10% Wikipedia passage index from a lexical knowledge database."""

import argparse
from collections import defaultdict
from contextlib import closing
from hashlib import file_digest, sha256
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import zlib

from scripts.data.prepare_open_qa_knowledge import KnowledgeWriter


def file_sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def select_documents(source, seed):
    groups = defaultdict(list)
    for doc_id, count, digest, title, origin in source.execute(
        "SELECT p.document, count(*), d.digest, d.title, d.source "
        "FROM passages AS p JOIN documents AS d ON d.id = p.document GROUP BY p.document"
    ):
        priority = sha256(f"{seed}:{digest}".encode()).digest()
        groups[origin].append((priority, doc_id, count, digest, title))

    totals = {origin: sum(doc[2] for doc in docs) for origin, docs in groups.items()}
    quotas = {origin: total // 10 for origin, total in totals.items()}
    unallocated = sum(totals.values()) // 10 - sum(quotas.values())
    for origin in sorted(totals, key=lambda key: (-(totals[key] % 10), key))[:unallocated]:
        quotas[origin] += 1

    documents = []
    limits = {}
    for origin, docs in sorted(groups.items()):
        remaining = quotas[origin]
        for _, doc_id, count, digest, title in sorted(docs):
            if remaining == 0:
                break
            keep = min(count, remaining)
            documents.append((doc_id, digest, title, origin))
            limits[doc_id] = keep
            remaining -= keep
    if not limits:
        raise ValueError("source must contain at least ten passages")
    return documents, limits, totals, quotas


def sample(source_path, output, seed):
    source_uri = source_path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(source_uri, uri=True)) as source, TemporaryDirectory(dir=output.parent) as staging:
        source.execute("PRAGMA temp_store=MEMORY")
        source.execute("PRAGMA cache_size=-65536")
        source.execute("BEGIN")
        documents, limits, totals, quotas = select_documents(source, seed)
        source.execute("CREATE TEMP TABLE chosen (id INTEGER PRIMARY KEY, title TEXT)")
        source.executemany("INSERT INTO chosen VALUES (?, ?)", ((doc_id, title) for doc_id, _, title, _ in documents))
        staged = Path(staging) / "knowledge.sqlite3"
        writer = KnowledgeWriter(staged)
        try:
            database = writer.database
            database.executemany("INSERT INTO documents VALUES (?, ?, ?, ?)", documents)
            seen = 0
            for passage_id, doc_id, text, title in source.execute(
                "SELECT p.id, p.document, p.text, c.title FROM passages AS p "
                "CROSS JOIN chosen AS c ON c.id = p.document ORDER BY p.id"
            ):
                if limits[doc_id] == 0:
                    continue
                database.execute("INSERT INTO passages VALUES (?, ?, ?)", (passage_id, doc_id, text))
                database.execute("INSERT INTO search(rowid, title, text) VALUES (?, ?, ?)",
                                 (passage_id, title, zlib.decompress(text).decode()))
                limits[doc_id] -= 1
                seen += 1
                if seen % 10000 == 0:
                    database.commit()
            database.commit()
            database.execute("ATTACH DATABASE ? AS original", (source_uri,))
            matches, = database.execute(
                "SELECT count(*) FROM passages AS p JOIN original.passages AS s "
                "ON s.id = p.id AND s.document = p.document AND s.text = p.text"
            ).fetchone()
            if any(limits.values()) or seen != sum(quotas.values()) or matches != seen:
                raise RuntimeError("sample did not preserve the selected source passages")
            database.execute("INSERT INTO search(search) VALUES ('integrity-check')")
            if database.execute("PRAGMA main.quick_check").fetchall() != [("ok",)]:
                raise RuntimeError("sample SQLite verification failed")
        finally:
            writer.close()

        report = {
            "selection": "SHA-256 ordered articles within each source, with only the quota-boundary article clipped",
            "seed": seed,
            "source_sha256": file_sha256(source_path),
            "source_bytes": source_path.stat().st_size,
            "sample_sha256": file_sha256(staged),
            "sample_bytes": staged.stat().st_size,
            "sample_documents": len(documents),
            "source_passages": sum(totals.values()),
            "sample_passages": sum(quotas.values()),
            "passages_by_source": {origin: {"source": total, "sample": quotas[origin]}
                                   for origin, total in sorted(totals.items())},
            "byte_exact_passages_verified": matches,
        }
        output.hardlink_to(staged)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=363611)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    print(json.dumps(sample(args.source, args.output, args.seed), indent=2))


if __name__ == "__main__":
    main()
