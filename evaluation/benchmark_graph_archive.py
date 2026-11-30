"""Check a portable graph archive against the complete logical state on disk."""

import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json, check
from models.file_hash import file_sha256
from runtime.graph_archive import export_archive, restore_archive
from runtime.graph_overlay_codec import decode_page
from runtime.mutable_graph import MutableGraph, json_bytes


def fingerprint(graph):
    hashes = {}
    queries = {
        "entities": "SELECT id,name FROM entities ORDER BY id",
        "sources": """SELECT subject,relation,target,source,present,version
                      FROM graph_sources ORDER BY subject,relation,target,source""",
        "history": """SELECT version,subject,relation,target,source,present
                      FROM graph_history ORDER BY version,subject,relation,target,source""",
        "events": "SELECT version,token,payload,revoked_version FROM graph_events ORDER BY version",
        "shards": "SELECT shard,data FROM graph_pages ORDER BY shard",
    }
    with graph.snapshot() as snapshot:
        for key, query in queries.items():
            hash_value = sha256()
            rows = 0
            for row in snapshot.db.execute(query):
                if key == "events":
                    row = [*row[:2], graph.event_payload(row[2]).decode(), row[3]]
                elif key == "shards":
                    row = [row[0], [[*address, sorted(patch.items())] for address, patch in sorted(decode_page(row[1]).items())]]
                hash_value.update(json_bytes(row) + b"\n")
                rows += 1
            hashes[key] = {"rows": rows, "sha256": hash_value.hexdigest()}
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--page-shift", type=int, default=10)
    args = parser.parse_args()
    if not args.database.is_file():
        parser.error("provide an existing standalone graph database")
    args.output.mkdir(parents=True, exist_ok=False)
    archive = args.output / "graph.jsonl.gz"
    with MutableGraph(args.database, page_shift=args.page_shift) as graph:
        started = perf_counter()
        receipt = export_archive(graph, archive)
        export_seconds = perf_counter() - started
        original = fingerprint(graph)
    with TemporaryDirectory(dir=args.output) as directory:
        replica = Path(directory) / "replica.sqlite"
        started = perf_counter()
        restored = restore_archive(archive, replica)
        restore_seconds = perf_counter() - started
        check(restored == receipt, "archive receipts differ")
        with MutableGraph(replica, page_shift=args.page_shift) as graph:
            check(fingerprint(graph) == original, "database restore differs from the logical source")
            check(graph.db.execute("PRAGMA integrity_check").fetchone() == ("ok",), "SQLite integrity check failed")
        restored_bytes = replica.stat().st_size
    atomic_json(args.output / "report.json", {"phase": "complete", "archive_bytes": archive.stat().st_size,
                "archive_sha256": file_sha256(archive), "input_database_bytes": args.database.stat().st_size,
                "restored_database_bytes": restored_bytes, "export_seconds": export_seconds,
                "restore_seconds": restore_seconds, "logical_state_verified": original, "receipt": receipt,
                "derived_cache": "recomputed on demand", "provenance": capture((
                    "evaluation/benchmark_graph_archive.py", "runtime/mutable_graph.py",
                    "runtime/graph_archive.py", "runtime/graph_overlay_codec.py"))})


if __name__ == "__main__":
    main()
