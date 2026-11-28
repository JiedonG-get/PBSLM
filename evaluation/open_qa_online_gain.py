"""Measure confirmed evidence addition and rollback on disjoint natural questions."""

import argparse
from collections import defaultdict
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch

from evaluation.open_qa_cache import RetrievalCache
from evaluation.open_qa_data import questions
from evaluation.provenance import capture
from models.duplex_lm import file_sha256
from runtime.online_learning import Feedback
from runtime.open_qa import (ExtractiveReader, LexicalKnowledge, NativeExtractiveReader,
                             benchmark_normalizer, exact_match)
from runtime.open_qa_memory import OpenQAMemory, open_evidence_session
from training.train_duplex_text import write_json


class FixedPassages:
    def __init__(self, path, passages):
        self.path = path
        self.passages = passages

    def retrieve(self, question, limit):
        return self.passages[question][:limit]


def choose(rows, knowledge, cache, normalize, cohort_size):
    candidates = []
    unaffected = []
    base = {}
    for row in rows:
        question = row["question"]
        pool = cache.lookup(knowledge, question)
        if pool is None:
            raise ValueError("all development questions need cached evidence")
        base[question] = pool[:10]
        aliases = [f" {text} " for alias in row["aliases"] if (text := normalize(alias))]
        matches = [any(alias in f" {text} " for alias in aliases)
                   for text in (normalize(passage["text"]) for passage in pool)]
        if not any(matches[:10]) and any(matches[10:]):
            index = next(index for index in range(10, len(pool)) if matches[index])
            candidates.append((row, pool[index], index + 1))
        else:
            unaffected.append(row)
    order = lambda row: sha256(f"online-evidence-172:{row['id']}".encode()).digest()
    candidates.sort(key=lambda item: order(item[0]))
    unaffected.sort(key=order)
    if len(candidates) < cohort_size * 2:
        raise ValueError(f"need {cohort_size * 2} depth-only evidence cases, found {len(candidates)}")
    return candidates[:cohort_size * 2], unaffected[:cohort_size], base, len(candidates)


def examine(ledger, cohorts, normalize):
    counts = {}
    answers = {}
    for name, rows in cohorts.items():
        matches = accepted = citations = 0
        for row in rows:
            answer, info = ledger.generate([], question=row["question"])
            answered = answer != "不确定"
            accepted += answered
            exact = answered and exact_match(answer, row["aliases"], normalize=normalize)
            matches += exact
            citations += bool(answered and any(item.get("event_id") for item in info["evidence"]))
            answers[row["id"]] = (answer, info["confidence"], info["candidate_answer"])
        counts[name] = {"questions": len(rows), "answered": accepted, "exact": matches,
                        "errors_among_answered": accepted - matches, "cites_active_update": citations}
    return counts, answers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("nq_open", "trivia_qa"), required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--knowledge", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--reader", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cohort-size", type=int, default=10)
    args = parser.parse_args()
    if args.cohort_size < 1:
        parser.error("positive cohort size required")
    torch.set_num_threads(2)
    rows = [row for row in questions(args.questions, args.dataset) if row["split"] == "test"]
    knowledge_hash = file_sha256(args.knowledge)
    signature = {"knowledge_sha256": knowledge_hash, "retrieval_pool": 40, "rerank": False, "focused_retrieval": False,
                 "runtime_sha256": file_sha256(Path(__file__).parents[1] / "runtime/open_qa.py")}
    normalize = benchmark_normalizer(args.dataset)
    with closing(LexicalKnowledge(args.knowledge)) as knowledge, closing(RetrievalCache(args.cache, signature)) as cache:
        selected, control, baseline_passages, eligible = choose(rows, knowledge, cache, normalize, args.cohort_size)
    reader = (NativeExtractiveReader(args.reader, args.tokenizer, device="cuda") if args.tokenizer
              else ExtractiveReader(args.reader, device="cuda"))
    reader_hash = file_sha256(args.reader if args.tokenizer else args.reader / "model.safetensors")
    adapter = OpenQAMemory(FixedPassages(args.knowledge, baseline_passages), reader, reader_hash,
                           threshold=.5, scoped=True)
    args.output.mkdir(parents=True, exist_ok=False)
    db = args.output / "ledger.sqlite3"
    events = [Feedback(f"evidence-{row['id']}", f"slot-{row['id']}", row["question"], passage["text"],
                       f"frozen-lexical-rank-{rank}-passage-{passage['id']}")
              for row, passage, rank in selected]
    size = args.cohort_size
    cohorts = {"first": [item[0] for item in selected[:size]],
               "second": [item[0] for item in selected[size:]], "untouched": control}
    snapshots, metrics = {}, {}
    with closing(adapter), closing(open_evidence_session(adapter, db, capacity=len(events))) as ledger:
        began = perf_counter()
        metrics["base"], snapshots["base"] = examine(ledger, cohorts, normalize)
        for stage, chunk in (("first_batch", events[:size]), ("second_batch", events[size:])):
            for event in chunk:
                ledger.apply(event)
            metrics[stage], snapshots[stage] = examine(ledger, cohorts, normalize)
        active_snapshot_bytes = len(adapter.checkpoint())
        for event in reversed(events):
            ledger.revoke(f"undo-{event.event_id}", target_id=event.event_id, source="controlled-rollback")
        metrics["revoked"], snapshots["revoked"] = examine(ledger, cohorts, normalize)
        receipt_hash = sha256(json.dumps(ledger.audit(), sort_keys=True).encode()).hexdigest()
    untouched = [row["id"] for row in control]
    first = [row["id"] for row in cohorts["first"]]
    if snapshots["base"] != snapshots["revoked"]:
        raise ValueError("revocation did not restore the baseline")
    if any(snapshot[identity] != snapshots["base"][identity] for snapshot in snapshots.values() for identity in untouched):
        raise ValueError("evidence outside a question's scope changed its output")
    if any(snapshots["first_batch"][identity] != snapshots["second_batch"][identity] for identity in first):
        raise ValueError("adding a new question scope changed a previous update")
    write_json(args.output / "report.json", {
        "phase": "finished", "stage": "development_intervention", "dataset": args.dataset,
        "question_sha256": file_sha256(args.questions), "knowledge_sha256": knowledge_hash,
        "neural_parameters": reader.parameters, "reader_sha256": reader_hash,
        "threshold": .5, "eligible_deeper_evidence": eligible, "stages": metrics,
        "updates": len(events), "all_untouched_predictions_preserved": True, "prior_updates_preserved": True,
        "full_rollback_restored": True, "active_snapshot_bytes": active_snapshot_bytes, "journal_bytes": db.stat().st_size,
        "audit_sha256": receipt_hash, "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
        "seconds": perf_counter() - began,
        "selection": "gold aliases select a verbatim passage at ranks 11-40 only when no alias occurs in the first ten; controlled evidence intervention with no gradient updates",
        "provenance": capture(("evaluation/open_qa_online_gain.py", "runtime/open_qa_memory.py", "runtime/open_qa.py")),
    })


if __name__ == "__main__":
    main()
