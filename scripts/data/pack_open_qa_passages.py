"""Re-encode lexical knowledge into lossless pages while preserving FTS row IDs."""

import argparse
from collections import defaultdict
from contextlib import closing
from hashlib import sha256
from itertools import groupby, islice
import json
from pathlib import Path
import random
import shutil
import sqlite3
import tempfile
from time import perf_counter
import zlib


RESERVE = 10 * (1 << 30)


def assemble(windows):
    body = bytearray()
    offsets = []
    previous = b""
    for window in windows:
        words = window.split(b" ", 48)
        overlap = b" ".join(words[:48])
        if (previous and overlap and previous.endswith(overlap)
                and (len(previous) == len(overlap) or previous[-len(overlap) - 1] == 32)):
            start = len(body) - len(overlap)
            body.extend(window[len(overlap):])
        else:
            start = len(body)
            body.extend(window)
        offsets.append((start, len(body)))
        previous = window
    return zlib.compress(body, level=6), offsets


def footprint(database):
    return dict(database.execute("SELECT name,SUM(pgsize) FROM dbstat GROUP BY name"))


def read_window(database, identity, *, paged):
    if not paged:
        (blob,) = database.execute("SELECT text FROM passages WHERE id=?", (identity,)).fetchone()
        return zlib.decompress(blob)
    first, last, blob = database.execute(
        "SELECT p.first_byte,p.last_byte,g.body FROM passages AS p "
        "JOIN passage_pages AS g ON g.id=p.page WHERE p.id=?", (identity,),
    ).fetchone()
    return zlib.decompress(blob)[first:last]


def verify(original, packed, sample_count):
    unpacked = original.execute("SELECT id,document,text FROM passages ORDER BY id")
    restored = packed.execute(
        "SELECT p.id,g.document,p.page,p.first_byte,p.last_byte,g.body "
        "FROM passages AS p JOIN passage_pages AS g ON p.page=g.id ORDER BY p.id"
    )
    digest = sha256()
    page = None
    count = 0
    sample = []
    rng = random.Random(519027)
    for (identity, document, text), row in zip(unpacked, restored, strict=True):
        other_id, other_document, page_id, first, last, body = row
        if page_id != page:
            window = zlib.decompress(body)
            page = page_id
        expected = zlib.decompress(text)
        if (identity, document) != (other_id, other_document) or expected != window[first:last]:
            raise ValueError(f"passage {identity} changed in the packed database")
        digest.update(sha256(expected).digest())
        count += 1
        choice = rng.randrange(count)
        if count <= sample_count:
            sample.append(identity)
        elif choice < sample_count:
            sample[choice] = identity
    rng.shuffle(sample)
    timings = defaultdict(list)
    # Alternating the read order reduces systematic warm-cache advantage.
    for index, identity in enumerate(sample):
        readers = ((False, original), (True, packed))
        if index % 2:
            readers = readers[::-1]
        for paged, database in readers:
            start = perf_counter()
            read_window(database, identity, paged=paged)
            timings["paged" if paged else "original"].append((perf_counter() - start) * 1000)
    quantiles = {}
    for name, values in timings.items():
        values.sort()
        quantiles[name] = {"p50": values[len(values) // 2], "p95": values[int(.95 * (len(values) - 1))]}
    return {"passages_verified": count, "ordered_text_sha256": digest.hexdigest(),
            "random_reads_per_layout": len(sample), "random_read_milliseconds": quantiles}


def convert(source, target, *, page_windows, random_reads, reserve=RESERVE, payload_only=False):
    if target.exists():
        raise FileExistsError(target)
    if shutil.disk_usage(target.parent).free < reserve + 2 * source.stat().st_size:
        raise ValueError("insufficient disk space for source-sized staging and output")
    with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)) as source_db:
        with tempfile.TemporaryDirectory(prefix=".pack-passages-", dir=target.parent) as temporary:
            staging_path = Path(temporary) / "staging.sqlite3"
            output = Path(temporary) / "packed.sqlite3"
            with closing(sqlite3.connect(staging_path)) as staging:
                source_db.backup(staging)
                if payload_only:
                    staging.execute("DROP TABLE search")
                staging.executescript(
                    "PRAGMA journal_mode=OFF;"
                    "DROP TABLE passages;"
                    "CREATE TABLE passage_pages(id INTEGER PRIMARY KEY,document INTEGER NOT NULL,body BLOB NOT NULL);"
                    "CREATE TABLE passages(id INTEGER PRIMARY KEY,page INTEGER NOT NULL,"
                    "first_byte INTEGER NOT NULL,last_byte INTEGER NOT NULL);"
                )
                # Adjacent passage IDs come from the writer's document stream.
                # Disjoint runs of a document can each use independent pages.
                rows = source_db.execute("SELECT document,id,text FROM passages ORDER BY id")
                pages = 0
                for document, document_rows in groupby(rows, key=lambda row: row[0]):
                    while batch := list(islice(document_rows, page_windows)):
                        body, offsets = assemble([zlib.decompress(row[2]) for row in batch])
                        cursor = staging.execute("INSERT INTO passage_pages(document,body) VALUES (?,?)", (document, body))
                        staging.executemany(
                            "INSERT INTO passages VALUES (?,?,?,?)",
                            [(row[1], cursor.lastrowid, *offset) for row, offset in zip(batch, offsets, strict=True)],
                        )
                        pages += 1
                        if pages % 1000 == 0 and shutil.disk_usage(target.parent).free < reserve:
                            raise RuntimeError("stopped conversion at the disk reserve")
                staging.commit()
                if shutil.disk_usage(target.parent).free < reserve + staging_path.stat().st_size:
                    raise RuntimeError("insufficient space to compact staging within the disk reserve")
                staging.execute("VACUUM INTO ?", (str(output),))
            with closing(sqlite3.connect(output)) as packed_db:
                if packed_db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                    raise ValueError("packed index failed SQLite integrity check")
                report = verify(source_db, packed_db, random_reads)
                report["original_tables_bytes"] = footprint(source_db)
                report["packed_tables_bytes"] = footprint(packed_db)
            report.update(original_bytes=source.stat().st_size, packed_bytes=output.stat().st_size,
                          page_windows=page_windows, pages=pages, payload_only=payload_only)
            # Same-filesystem link publishes the verified output without overwriting a peer.
            target.hardlink_to(output)
            return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--page-windows", type=int, default=8)
    parser.add_argument("--random-reads", type=int, default=10000)
    parser.add_argument("--payload-only", action="store_true", help="omit the FTS index when another index provides passage IDs")
    args = parser.parse_args()
    if not 1 <= args.page_windows <= 32 or args.random_reads < 1:
        parser.error("one to 32 windows per page and a positive read count are required")
    report = convert(args.source, args.output, page_windows=args.page_windows, random_reads=args.random_reads,
                     payload_only=args.payload_only)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
