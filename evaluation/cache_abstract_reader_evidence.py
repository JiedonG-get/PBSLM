"""Cache BM25 evidence IDs for the frozen questions and sampled Wikipedia index."""

import argparse
from contextlib import closing
import gzip
import json
from pathlib import Path
from shutil import disk_usage

from evaluation.open_qa_cache import RetrievalCache, RetrievalWorkers
from models.file_hash import file_sha256
from runtime import open_qa
from runtime.open_qa import LexicalKnowledge


PASSAGES = 20


def signature(knowledge):
    return {"knowledge_sha256": file_sha256(knowledge), "retrieval_pool": PASSAGES,
            "rerank": False, "focused_retrieval": False, "runtime_sha256": file_sha256(Path(open_qa.__file__))}


def frozen_questions(folder):
    manifest = json.loads((folder / "manifest.json").read_bytes())
    path = folder / "frozen-questions.jsonl.gz"
    if file_sha256(path) != manifest["frozen_question_sha256"]:
        raise ValueError("frozen questions differ from the original manifest")
    with gzip.open(path, "rt", encoding="utf-8") as source:
        return list(map(json.loads, source))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--knowledge", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6, choices=range(1, 13), metavar="[1-12]")
    args = parser.parse_args()
    rows = frozen_questions(args.questions)
    with (closing(LexicalKnowledge(args.knowledge)) as knowledge,
          closing(RetrievalCache(args.output, signature(args.knowledge))) as cache,
          closing(RetrievalWorkers(knowledge, args.workers)) as workers):
        # Resume from stored IDs. Each committed batch is usable by subsequent evaluations.
        done = {query for (query,) in cache.database.execute("SELECT question FROM evidence")}
        rows = [{"question": query} for query in dict.fromkeys(row["question"] for row in rows) if query not in done]
        for start in range(0, len(rows), 48):
            batch = rows[start:start + 48]
            if disk_usage(args.output).free < 10 * (1 << 30):
                raise RuntimeError("evidence caching reached the disk headroom reserve")
            for _ in workers.batch(batch, cache, PASSAGES):
                pass
            cache.commit()
            if start % 480 == 0 or start + 48 >= len(rows):
                print(json.dumps({"cached": len(done) + start + len(batch), "total": len(done) + len(rows)}), flush=True)


if __name__ == "__main__":
    main()
