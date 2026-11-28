"""Prefetch a frozen evaluation's tail into its existing retrieval cache."""

import argparse
from contextlib import closing
import gzip
import json
from pathlib import Path
import sqlite3

from evaluation.open_qa_cache import RetrievalWorkers
from models.file_hash import file_sha256
from runtime import open_qa
from runtime.open_qa import LexicalKnowledge


def run(args):
    manifest = json.loads((args.run / "manifest.json").read_bytes())
    frozen = args.run / "frozen-questions.jsonl.gz"
    if file_sha256(frozen) != manifest["frozen_question_sha256"]:
        raise ValueError("frozen questions differ from their manifest")
    if file_sha256(args.knowledge) != manifest["knowledge_sha256"]:
        raise ValueError("knowledge differs from the frozen evaluation")
    signature = {key: manifest[key] for key in ("knowledge_sha256", "retrieval_pool", "rerank", "focused_retrieval")}
    signature["runtime_sha256"] = file_sha256(Path(open_qa.__file__))
    expected_sources = manifest["provenance"]["source_sha256_at_capture"]
    if signature["runtime_sha256"] != expected_sources["runtime/open_qa.py"]:
        raise ValueError("retrieval implementation differs from the frozen evaluation")
    with gzip.open(frozen, "rt", encoding="utf-8") as stream:
        questions = list(dict.fromkeys(json.loads(line)["question"] for line in stream))
    rows = [{"question": question} for question in reversed(questions)]
    populated = 0
    with (closing(LexicalKnowledge(args.knowledge)) as corpus,
          closing(sqlite3.connect(args.cache.resolve().as_uri() + "?mode=rw", uri=True, timeout=120.)) as cache,
          closing(RetrievalWorkers(corpus, args.workers)) as workers):
        stored = cache.execute("SELECT signature FROM metadata").fetchone()
        if stored is None or json.loads(stored[0]) != signature:
            raise ValueError("retrieval cache differs from the frozen corpus or policy")
        for first in range(0, len(rows), 48):
            if populated >= args.limit or (args.run / "report.json").is_file():
                break
            status = json.loads((args.run / "status.json").read_bytes())
            if first + 48 >= len(rows) - status["completed"]:
                break
            pending = [row for row in rows[first:first + min(48, args.limit - populated)]
                       if cache.execute("SELECT 1 FROM evidence WHERE question=?", (row["question"],)).fetchone() is None]
            retrieved = []
            for row, (passages, _, _) in zip(pending, workers.batch(
                    pending, None, signature["retrieval_pool"], rerank=signature["rerank"],
                    focused=signature["focused_retrieval"]), strict=True):
                fields = [(passage["id"], passage["score"]) for passage in passages]
                retrieved.append((row["question"], json.dumps(fields, separators=(",", ":"))))
            if not retrieved:
                continue
            with cache:
                marker = cache.total_changes
                cache.executemany("INSERT OR IGNORE INTO evidence VALUES (?,?)", retrieved)
                populated += cache.total_changes - marker
                for question, predicted in retrieved:
                    (prior,) = cache.execute("SELECT passages FROM evidence WHERE question=?", (question,)).fetchone()
                    if prior != predicted:
                        raise RuntimeError("a concurrently populated cache entry disagrees with the retrieval")
            print(json.dumps({"prefetched_passage_lists": populated, "frozen_question_sha256":
                              manifest["frozen_question_sha256"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--knowledge", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--limit", type=int, default=4096)
    args = parser.parse_args()
    if not 1 <= args.workers <= 16 or args.limit < 1:
        parser.error("use one to sixteen workers and a positive prefetch budget")
    run(args)


if __name__ == "__main__":
    main()
