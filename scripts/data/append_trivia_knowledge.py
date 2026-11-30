"""Append only TriviaQA training Wikipedia documents, releasing each source shard."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys
from time import sleep

import pyarrow.parquet as pq

from scripts.data.prepare_open_qa_knowledge import KnowledgeWriter, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--revisions", type=Path, required=True)
    parser.add_argument("--knowledge", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--maximum-gib", type=float, default=6.)
    parser.add_argument("--wait-pid", type=int)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    while not (args.knowledge / "report.json").exists():
        if args.wait_pid is not None:
            process = Path("/proc", str(args.wait_pid), "stat")
            if not process.exists() or process.read_text().rsplit(") ", 1)[-1].startswith("Z "):
                raise RuntimeError("base knowledge preparation stopped before completing")
        sleep(30)
    revisions = json.loads(args.revisions.read_bytes())
    sources = json.loads(args.sources.read_bytes())
    report = {"format": "pbslm.trivia_training_knowledge.v1", "completed": [],
              "source_selection": "Wikipedia entity_pages from TriviaQA rc.wikipedia training shards only",
              "excluded_fields": ["question", "answer", "question_id", "search_results"]}
    writer = KnowledgeWriter(args.knowledge / "knowledge.sqlite3", maximum_gib=args.maximum_gib, append=True)
    try:
        for source in sources:
            name = source["path"]
            path = args.work / Path(name).name
            digest = source["lfs"]["oid"]
            url = f"https://hf-mirror.com/datasets/mandarjoshi/trivia_qa/resolve/{revisions['trivia']['sha']}/{name}?download=true"
            if not path.exists():
                subprocess.run([sys.executable, "-B", "-u", "-m", "scripts.data.download_pinned_file",
                                "--url", url, "--output", str(path), "--sha256", digest, "--workers", "8"], check=True)
            with path.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError("training Wikipedia shard differs from the pinned source")
            rows = 0
            for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=["entity_pages"]):
                for item in batch.to_pylist():
                    pages = item["entity_pages"]
                    for title, context in zip(pages["title"], pages["wiki_context"], strict=True):
                        writer.add(title + "\n" + context, "trivia-training-wikipedia")
                    rows += 1
                if not writer.commit():
                    report["budget_reached"] = True
                    break
            report["completed"].append({"path": name, "sha256": digest, "rows": rows,
                                         "documents": writer.documents, "passages": writer.passages,
                                         "knowledge_bytes": writer.path.stat().st_size})
            write_json(args.knowledge / "trivia-progress.json", {"phase": "running", **report})
            print(report["completed"][-1], flush=True)
            # The source remains pinned and remotely downloadable, with its digest in the report.
            path.unlink()
            if report.get("budget_reached"):
                break
    finally:
        writer.close()
    write_json(args.knowledge / "trivia-report.json", {"phase": "finished", **report})


if __name__ == "__main__":
    main()
