"""Build a disk-bounded lexical knowledge file from training-only Wikipedia documents."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import sqlite3
import time
import urllib.error
import urllib.request
import zlib

from scripts.data.download_pinned_file import read_range


def write_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


class KnowledgeWriter:
    def __init__(self, path, *, maximum_gib=5., append=False):
        self.path = path
        self.maximum_bytes = int(maximum_gib * (1 << 30))
        self.database = sqlite3.connect(path)
        self.database.execute("PRAGMA cache_size = -32768")
        self.database.execute("PRAGMA temp_store = MEMORY")
        if not append:
            self.database.execute("CREATE TABLE documents (id INTEGER PRIMARY KEY, digest TEXT UNIQUE, title TEXT, source TEXT)")
            self.database.execute("CREATE TABLE passages (id INTEGER PRIMARY KEY, document INTEGER, text BLOB)")
            self.database.execute("CREATE VIRTUAL TABLE search USING fts5(title, text, content='', tokenize='porter unicode61', detail=full)")
        self.documents = self.database.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        self.passages = self.database.execute("SELECT COUNT(*) FROM passages").fetchone()[0]

    def add(self, text, source):
        text = re.sub(r"[ \t]+", " ", text).strip()
        if not text:
            return
        digest = sha256(text.encode()).hexdigest()
        first, _, rest = text.partition("\n")
        title = first.removesuffix(" - wikipedia")[:256]
        prior = self.database.execute("SELECT id FROM documents WHERE digest = ?", (digest,)).fetchone()
        if prior:
            return
        cursor = self.database.execute("INSERT INTO documents(digest,title,source) VALUES (?,?,?)", (digest, title, source))
        document = cursor.lastrowid
        words = text.split()
        for start in range(0, len(words), 96):
            content = " ".join(words[start:start + 144])
            if len(content) < 40:
                continue
            cursor = self.database.execute("INSERT INTO passages(document,text) VALUES (?,?)",
                                           (document, zlib.compress(content.encode(), level=6)))
            self.database.execute("INSERT INTO search(rowid,title,text) VALUES (?,?,?)", (cursor.lastrowid, title, content))
            self.passages += 1
        self.documents += 1
        if self.documents % 100 == 0:
            self.database.commit()

    def commit(self):
        self.database.commit()
        used = self.path.stat().st_size
        if used > self.maximum_bytes:
            return False
        if shutil.disk_usage(self.path).free < 10 * (1 << 30):
            raise RuntimeError("knowledge preparation reached the disk headroom reserve")
        return True

    def close(self):
        self.database.commit()
        self.database.close()


def natural_questions(writer, url, output, maximum_documents):
    offset = 0
    rows = 0
    prefix = sha256()
    complete = False
    for attempt in range(12):
        request = urllib.request.Request(url, headers={"Range": f"bytes={offset}-"})
        try:
            with urllib.request.urlopen(request, timeout=60) as stream:
                if offset and (stream.status != 206 or not stream.headers.get("Content-Range", "").startswith(f"bytes {offset}-")):
                    raise RuntimeError("source did not honor an exact resume offset")
                for line in stream:
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as error:
                        raise OSError("source ended within a JSON row") from error
                    writer.add(row["context"], "nq-training-wikipedia")
                    prefix.update(line)
                    offset += len(line)
                    rows += 1
                    if rows % 1000 == 0:
                        state = {"phase": "building", "source": url, "source_rows": rows, "source_bytes": offset,
                                 "source_prefix_sha256": prefix.hexdigest(), "documents": writer.documents,
                                 "passages": writer.passages, "database_bytes": writer.path.stat().st_size,
                                 "disk_free_bytes": shutil.disk_usage(writer.path).free,
                                 "utc": datetime.now(timezone.utc).isoformat()}
                        write_json(output / "status.json", state)
                        print(state, flush=True)
                        if not writer.commit() or writer.documents >= maximum_documents:
                            return {**state, "complete_source": False}
                complete = True
                break
        except (OSError, urllib.error.URLError) as error:
            print({"retry": attempt, "offset": offset, "error": str(error)}, flush=True)
            writer.commit()
            time.sleep(min(30, 2 ** attempt))
    if not complete:
        raise RuntimeError("training-document source exhausted network retries")
    return {"source": url, "source_rows": rows, "source_bytes": offset, "source_prefix_sha256": prefix.hexdigest(),
            "documents": writer.documents, "passages": writer.passages, "complete_source": complete}


def parallel_natural_questions(writer, url, output, maximum_documents, workers):
    request = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    with urllib.request.urlopen(request, timeout=30) as response:
        size = int(response.headers["Content-Range"].split("/")[1])
    chunk = 2097152
    ranges = iter((start, min(size, start + chunk) - 1) for start in range(0, size, chunk))
    waiting = deque()
    prefix = sha256()
    remainder = b""
    rows = offset = 0
    finished = False
    with ThreadPoolExecutor(max_workers=workers) as pool:
        def submit():
            nonlocal finished
            item = next(ranges, None)
            if item is None:
                finished = True
            else:
                waiting.append(pool.submit(read_range, url, *item))

        for _ in range(workers):
            submit()
        while waiting:
            raw = waiting.popleft().result()
            if not finished:
                submit()
            data = remainder + raw
            lines = data.split(b"\n")
            remainder = lines.pop()
            for line in lines:
                row = json.loads(line)
                writer.add(row["context"], "nq-training-wikipedia")
                prefix.update(line + b"\n")
                offset += len(line) + 1
                rows += 1
            state = {"phase": "building", "source": url, "source_rows": rows, "source_bytes": offset,
                     "source_prefix_sha256": prefix.hexdigest(), "documents": writer.documents,
                     "passages": writer.passages, "database_bytes": writer.path.stat().st_size,
                     "disk_free_bytes": shutil.disk_usage(writer.path).free,
                     "utc": datetime.now(timezone.utc).isoformat()}
            write_json(output / "status.json", state)
            if rows // 1000 != (rows - len(lines)) // 1000:
                print(state, flush=True)
            if not writer.commit() or writer.documents >= maximum_documents:
                for future in waiting:
                    future.cancel()
                return {**state, "complete_source": False}
    if remainder.strip():
        writer.add(json.loads(remainder)["context"], "nq-training-wikipedia")
        rows += 1
        prefix.update(remainder)
        offset += len(remainder)
    return {"source": url, "source_rows": rows, "source_bytes": offset, "source_prefix_sha256": prefix.hexdigest(),
            "documents": writer.documents, "passages": writer.passages, "complete_source": offset == size}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revisions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--maximum-gib", type=float, default=5.)
    parser.add_argument("--maximum-documents", type=int, default=200000)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.maximum_gib <= 0 or args.maximum_documents < 1 or args.workers < 1:
        parser.error("positive storage and document budgets are required")
    args.output.mkdir(parents=True, exist_ok=False)
    revisions = json.loads(args.revisions.read_bytes())
    url = f"https://hf-mirror.com/datasets/LLukas22/nq/resolve/{revisions['nq']['sha']}/train.json?download=true"
    writer = KnowledgeWriter(args.output / "knowledge.sqlite3", maximum_gib=args.maximum_gib)
    try:
        if args.workers == 1:
            report = natural_questions(writer, url, args.output, args.maximum_documents)
        else:
            report = parallel_natural_questions(writer, url, args.output, args.maximum_documents, args.workers)
    finally:
        writer.close()
    report.update(phase="finished", database_bytes=(args.output / "knowledge.sqlite3").stat().st_size,
                  source_selection="training partition only; document content deduplicated without evaluation questions or answers",
                  passage_words=144, passage_stride=96, compression="per-passage zlib level 6 + contentless SQLite FTS5")
    write_json(args.output / "report.json", report)


if __name__ == "__main__":
    main()
