"""Compile exact term and title posting masks from the sampled Wikipedia index."""

import argparse
from contextlib import closing
import json
from pathlib import Path
from shutil import disk_usage
import sqlite3
from tempfile import TemporaryDirectory
from time import perf_counter

from models.file_hash import file_sha256
from runtime.bit_evidence import PAGE_BITS, BitEvidence
from scripts.data.prepare_open_qa_knowledge import write_json


def masks(source, term, size):
    combined, titles = {}, {}
    for address, column in source.execute("SELECT doc,col FROM positions WHERE term=?", (term,)):
        page, offset = divmod(address, PAGE_BITS)
        bit = 1 << offset
        combined[page] = combined.get(page, 0) | bit
        if column == "title":
            titles[page] = titles.get(page, 0) | bit
    return (BitEvidence(size, tuple(sorted(combined.items()))), BitEvidence(size, tuple(sorted(titles.items()))))


def compile_index(knowledge, destination, minimum_frequency, maximum_terms):
    started = perf_counter()
    if destination.exists():
        raise FileExistsError(destination)
    if disk_usage(destination.parent).free < 10 * (1 << 30):
        raise RuntimeError("insufficient disk headroom to compile postings")
    uri = knowledge.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as source, TemporaryDirectory(dir=destination.parent) as work:
        source.execute("PRAGMA cache_size=-96000")
        source.execute("CREATE VIRTUAL TABLE temp.vocabulary USING fts5vocab(main,search,'row')")
        source.execute("CREATE VIRTUAL TABLE temp.positions USING fts5vocab(main,search,'instance')")
        size, passages = source.execute("SELECT max(id)+1, count(*) FROM passages").fetchone()
        terms = source.execute("SELECT term,doc FROM vocabulary WHERE doc>=? AND length(term)>1 ORDER BY doc DESC,term LIMIT ?",
                               (minimum_frequency, maximum_terms)).fetchall()
        path = Path(work) / destination.name
        knowledge_hash = file_sha256(knowledge)
        postings_count, title_count = 0, 0
        with closing(sqlite3.connect(path)) as database:
            database.execute("PRAGMA cache_size=-24000")
            database.execute("CREATE TABLE metadata (knowledge_sha256 TEXT, passages INTEGER, address_size INTEGER)")
            database.execute("CREATE TABLE postings (term TEXT PRIMARY KEY, df INTEGER, positions BLOB, title BLOB) WITHOUT ROWID")
            database.execute("INSERT INTO metadata VALUES (?, ?, ?)", (knowledge_hash, passages, size))
            for index, (term, count) in enumerate(terms, 1):
                match, title = masks(source, term, size)
                if match.count() != count:
                    raise ValueError(f"posting counts differ from FTS vocabulary for {term!r}")
                match_bytes, title_bytes = match.dumps(), title.dumps()
                database.execute("INSERT INTO postings VALUES (?, ?, ?, ?)", (term, count, match_bytes, title_bytes))
                postings_count += count
                title_count += title.count()
                if index % 512 == 0:
                    database.commit()
                    if disk_usage(destination.parent).free < 10 * (1 << 30):
                        raise RuntimeError("binary postings reached the disk headroom reserve")
                    print(json.dumps({"terms_written": index, "terms": len(terms), "bytes": path.stat().st_size}), flush=True)
            database.commit()
            if database.execute("PRAGMA quick_check").fetchone() != ("ok",):
                raise ValueError("binary posting index failed its SQLite integrity check")
        result = {"phase": "finished", "knowledge_sha256": knowledge_hash, "sha256": file_sha256(path),
                  "bytes": path.stat().st_size, "passages": passages, "address_size": size, "terms": len(terms),
                  "minimum_frequency": minimum_frequency, "maximum_terms": maximum_terms, "postings": postings_count,
                  "title_postings": title_count, "seconds": perf_counter() - started}
        destination.hardlink_to(path)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--knowledge", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--minimum-frequency", type=int, default=12)
    parser.add_argument("--maximum-terms", type=int, default=30000)
    args = parser.parse_args()
    if min(args.minimum_frequency, args.maximum_terms) < 1:
        parser.error("minimum frequency and maximum vocabulary must be positive")
    result = compile_index(args.knowledge, args.output, args.minimum_frequency, args.maximum_terms)
    write_json(args.output.with_suffix(".json"), result)


if __name__ == "__main__":
    main()
