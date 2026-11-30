"""Compile and verify a lossless prefix-paged Wikidata alias table."""

import argparse
from contextlib import closing
from itertools import islice
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile
from time import perf_counter

from models.file_hash import file_sha256
from models.graph_alias_pages import decode_aliases, encode_aliases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--page-size", type=int, default=128)
    args = parser.parse_args()
    if not 8 <= args.page_size <= 512 or args.output.exists():
        parser.error("select a new file and a page size from 8 to 512")
    reserve = 10 * (1 << 30)
    if shutil.disk_usage(args.output.parent).free < reserve + args.source.stat().st_size:
        raise RuntimeError("insufficient disk headroom for the staged dictionary")
    began = perf_counter()
    with tempfile.TemporaryDirectory(prefix=".graph-alias-pages-", dir=args.output.parent) as staging:
        target = Path(staging) / "alias-pages.sqlite3"
        with (
            closing(sqlite3.connect(args.source.resolve().as_uri() + "?mode=ro", uri=True)) as src,
            closing(sqlite3.connect(target)) as dst,
            dst,
        ):
            dst.executescript(
                "PRAGMA journal_mode=OFF;"
                "CREATE TABLE alias_pages(anchor TEXT PRIMARY KEY,body BLOB NOT NULL) WITHOUT ROWID;"
                "CREATE TABLE labels(entity INTEGER PRIMARY KEY,name TEXT NOT NULL);"
                "CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL) WITHOUT ROWID;"
            )
            dst.executemany("INSERT INTO labels VALUES (?,?)",
                            src.execute("SELECT entity,name FROM labels ORDER BY entity"))
            dst.executemany("INSERT INTO metadata VALUES (?,?)", src.execute("SELECT key,value FROM metadata"))
            aliases = src.execute("SELECT name,entity FROM aliases ORDER BY name")
            count = pages = 0
            while chunk := list(islice(aliases, args.page_size)):
                dst.execute("INSERT INTO alias_pages VALUES (?,?)", (chunk[0][0], encode_aliases(chunk)))
                count += len(chunk)
                pages += 1
                if pages % 512 == 0 and shutil.disk_usage(args.output.parent).free < reserve:
                    raise RuntimeError("dictionary conversion reached the disk reserve")
            if dst.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                raise ValueError("packed dictionary did not pass SQLite validation")
            original = src.execute("SELECT name,entity FROM aliases ORDER BY name")
            decoded = (entry for anchor, body in dst.execute("SELECT anchor,body FROM alias_pages ORDER BY anchor")
                       for entry in decode_aliases(body))
            for before, after in zip(original, decoded, strict=True):
                if before != after:
                    raise ValueError("prefix paging changed an alias binding")
        args.output.hardlink_to(target)
    result = {"phase": "finished", "original_bytes": args.source.stat().st_size,
              "packed_bytes": args.output.stat().st_size, "aliases_verified": count, "pages": pages,
              "page_size": args.page_size, "original_sha256": file_sha256(args.source),
              "packed_sha256": file_sha256(args.output), "build_and_validation_seconds": perf_counter() - began}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
