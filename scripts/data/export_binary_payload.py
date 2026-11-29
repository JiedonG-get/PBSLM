"""Export Wikipedia text and address metadata for the binary index."""

import argparse
from contextlib import closing
from pathlib import Path
from shutil import disk_usage
import sqlite3
from tempfile import TemporaryDirectory

from models.file_hash import file_sha256
from scripts.data.prepare_open_qa_knowledge import write_json


def export(knowledge, index, output):
    if output.exists():
        raise FileExistsError(output)
    usage = disk_usage(output.parent)
    if usage.free < 10 * (1 << 30) + knowledge.stat().st_size:
        raise RuntimeError("insufficient disk headroom to export the binary payload")
    digest = file_sha256(knowledge)
    with closing(sqlite3.connect(index.resolve().as_uri() + "?mode=ro", uri=True)) as postings:
        expected, n_passages = postings.execute("SELECT knowledge_sha256, passages FROM metadata").fetchone()
    if digest != expected:
        raise ValueError("index was created from a different knowledge file")
    with TemporaryDirectory(dir=output.parent) as staging:
        path = Path(staging) / output.name
        with closing(sqlite3.connect(path)) as database:
            database.execute("ATTACH DATABASE ? AS original", (knowledge.resolve().as_uri() + "?mode=ro",))
            database.execute("CREATE TABLE documents (id INTEGER PRIMARY KEY, digest TEXT, title TEXT, source TEXT)")
            database.execute("CREATE TABLE passages (id INTEGER PRIMARY KEY, document INTEGER, text BLOB)")
            database.execute("CREATE TABLE binary_payload (knowledge_sha256 TEXT)")
            database.execute("INSERT INTO binary_payload VALUES (?)", (digest,))
            database.execute("INSERT INTO documents SELECT * FROM original.documents")
            database.execute("INSERT INTO passages SELECT * FROM original.passages")
            match, = database.execute(
                "SELECT count(*) FROM passages p JOIN original.passages s ON p.id=s.id AND p.document=s.document AND p.text=s.text"
            ).fetchone()
            if match != n_passages or database.execute("PRAGMA main.quick_check").fetchone() != ("ok",):
                raise ValueError("payload did not preserve every indexed passage")
            database.commit()
        report = {"phase": "finished", "knowledge_sha256": digest, "binary_sha256": file_sha256(index),
                  "payload_sha256": file_sha256(path), "passages_verified": match,
                  "payload_bytes": path.stat().st_size, "index_bytes": index.stat().st_size,
                  "combined_bytes": path.stat().st_size + index.stat().st_size,
                  "baseline_bytes": knowledge.stat().st_size}
        output.hardlink_to(path)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("knowledge", "index", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output.with_suffix(".json"), export(args.knowledge, args.index, args.output))


if __name__ == "__main__":
    main()
