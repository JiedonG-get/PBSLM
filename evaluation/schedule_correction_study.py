"""Compare frozen text QA and executable proofs on online schedule revisions."""

import argparse
import asyncio
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import random
import sqlite3
from time import perf_counter

import torch

from evaluation.provenance import capture
from evaluation.schedule_correction_cases import STAGES
from models.file_hash import file_sha256
from runtime.duplex import DuplexSession, Pulse
from runtime.narrative_duplex import GroundedDuplexEngine
from runtime.online_learning import Feedback, OnlineLearningSession
from runtime.open_qa import fts_expression, query_terms
from runtime.schedule_memory import ScheduleMemory, compare_floors
from training.train_duplex_text import write_json


LABELS = ("yes", "no", "conflict", "unknown")
METHODS = ("bm25_top6", "all_text", "relevant_text", "structured_text", "joined_floors", "execution")
MODEL_SHA256 = "495fa51e204676f1a857a9fc13c4c89f3f5ba9f480b898cebca02add25e6d749"
INSTRUCTION = (
    "Answer with exactly one label: yes, no, conflict, unknown. A schedule assigns an event to a room. "
    "A floor directory links a room to a floor. If current facts allow both yes and no, answer conflict. "
    "If required information is missing, answer unknown. Otherwise answer yes or no."
)


class FrozenModel:
    def __init__(self, directory, device, *, choices=LABELS):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            directory, local_files_only=True, dtype=dtype).eval().to(device)
        self.device = device
        self.choices = tuple(choices)
        self.labels = self.tokenizer(list(self.choices), padding=True, return_tensors="pt")["input_ids"].to(device)
        self.parameters = sum(parameter.numel() for parameter in self.model.parameters())
        if self.parameters >= 100_000_000:
            raise ValueError("checkpoint exceeds the parameter budget")

    @torch.inference_mode()
    def score(self, prompts, *, choices=None):
        encoded = self.tokenizer(prompts, padding=True, return_tensors="pt").to(self.device)
        lengths = encoded["attention_mask"].sum(dim=-1).tolist()
        if max(lengths) > 512:
            raise ValueError("input exceeds the shared token ceiling")
        options = self.labels if choices is None else self.tokenizer(list(choices), padding=True, return_tensors="pt")["input_ids"].to(self.device)
        option_count = len(options)
        inputs = {name: value.repeat_interleave(option_count, dim=0) for name, value in encoded.items()}
        labels = options.repeat(len(prompts), 1)
        valid = labels != self.tokenizer.pad_token_id
        logits = self.model(**inputs, labels=labels.masked_fill(~valid, -100)).logits.float()
        scores = logits.log_softmax(dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        scores = scores.masked_fill(~valid, 0).sum(dim=-1).reshape(-1, option_count)
        return scores, lengths

    def answer(self, prompts):
        scores, lengths = self.score(prompts)
        return [self.choices[index] for index in scores.argmax(dim=-1).tolist()], lengths


def retrieve(records, queries):
    with closing(sqlite3.connect(":memory:")) as index:
        index.execute("CREATE VIRTUAL TABLE docs USING fts5(text, tokenize='porter unicode61')")
        index.executemany("INSERT INTO docs(rowid,text) VALUES (?,?)",
                          [(i, record.answer) for i, record in enumerate(records, start=1)])
        return [[records[i - 1] for (i,) in index.execute(
            "SELECT rowid FROM docs WHERE docs MATCH ? ORDER BY bm25(docs), rowid LIMIT 6",
            (fts_expression(query_terms(query)),))] for query in queries]


def make_prompt(question, passages):
    return INSTRUCTION + "\nCurrent notes:\n" + "\n".join(passages) + "\nQuestion: " + question + "\nLabel:"


def outcomes(case, ledger, *, case_order, rephrase):
    revisions = [None, Feedback(**case["revision"]), Feedback(**case["conflicting"]), "disputed", "revision"]
    rows = []
    inputs = {name: [] for name in METHODS[:-1]}
    slots = [row["slot"] for row in case["documents"] + [case["conflicting"]]]
    case_order.shuffle(slots)
    position = {slot: index for index, slot in enumerate(slots)}
    for stage, revision in zip(STAGES, revisions, strict=True):
        if isinstance(revision, Feedback):
            ledger.apply(revision)
        elif revision:
            ledger.revoke(f"revoke-{revision}", target_id=revision, source="schedule-auditor")
        # Use a fixed random source order, independent of notice recency.
        records = sorted(ledger.adapter.records, key=lambda record: position[record.slot])
        questions = case["questions"]
        texts = [item["stage_questions"][stage] if rephrase else item["text"] for item in questions]
        raw = retrieve(records, texts)
        for question, text, retrieved in zip(questions, texts, raw, strict=True):
            verdict = compare_floors(ledger.adapter.facts, text)
            current = {record.event_id for record in records}
            if not set(verdict.event_ids) <= current:
                raise ValueError("proof cited a superseded or withdrawn entry")
            views = {
                "bm25_top6": [row.answer for row in retrieved],
                "all_text": [row.answer for row in records],
                "relevant_text": [row.answer for row in records if row.event_id in verdict.event_ids],
                "structured_text": verdict.premises,
                "joined_floors": verdict.joined,
            }
            for name, passages in views.items():
                inputs[name].append(make_prompt(text, passages))
            rows.append({"id": case["id"], "kind": case["kind"], "stage": stage, "category": question["category"],
                         "question": text, "expected": question["expected"][stage], "evidence_ids": verdict.event_ids,
                         "execution": verdict.label})
    return rows, inputs


async def interrupt_during_output(ledger, case):
    """Queue a confirmed correction after the scheduler commits its first output token."""
    events = []
    with_input = []

    def output(event):
        if not with_input:
            with_input.append(session.feedback(Feedback(**case["revision"])))

    engine = GroundedDuplexEngine(ledger)
    session = DuplexSession(engine, ledger=ledger, on_output=output, on_event=events.append, output_interval=.001)
    try:
        question = case["questions"][0]
        initial = await session.submit(Pulse(text=question["text"]))
        await session.flush(timeout=5)
        update = await with_input[0]
    finally:
        await session.close()
    corrected = [row["text"] for row in events if row["kind"] == "output_committed"
                 and row["speech_epoch"] == update["speech_epoch"]]
    stale = sum(row["kind"] == "output_committed" and row["at"] > update["at"] and
                row["speech_epoch"] == initial["speech_epoch"] for row in events)
    result = {"arrived_during_output": update["during_speech"], "action": update["action"],
              "corrected_text": "".join(corrected), "stale_tokens": stale,
              "passed": update["during_speech"] and update["action"] == "revise" and not stale
              and "".join(corrected) == f"Correction, {question['expected']['corrected']}."}
    return result, events


def count_results(rows, method):
    correct = sum(row[method] == row["expected"] for row in rows)
    categories = {}
    for category in dict.fromkeys(row["category"] for row in rows):
        selected = [row for row in rows if row["category"] == category]
        episodes = {}
        for row in selected:
            episodes.setdefault(row["id"], {})[row["stage"]] = row
        categories[category] = {
            "correct": sum(row[method] == row["expected"] for row in selected), "questions": len(selected),
            "by_stage": {stage: sum(group[stage][method] == group[stage]["expected"] for group in episodes.values()) for stage in STAGES},
            "complete_episodes": sum(all(row[method] == row["expected"] for row in group.values())
                                     for group in episodes.values()),
            "correct_before_and_after_correction": sum(all(group[stage][method] == group[stage]["expected"]
                                                            for stage in ("initial", "corrected")) for group in episodes.values()),
            "correct_after_rollback": sum(group["initial"][method] == group["restored"][method] == group["initial"]["expected"]
                                           for group in episodes.values()),
        }
    return {"correct": correct, "questions": len(rows), "by_category": categories,
            "confusion": dict(Counter(f'{row["expected"]}->{row[method]}' for row in rows))}


def run(args):
    torch.set_num_threads(2)
    if file_sha256(args.model / "model.safetensors") != MODEL_SHA256:
        raise ValueError("shared model does not match the pinned FLAN-T5-small weights")
    cases = json.loads(args.cases.read_bytes())[args.split]
    args.output.mkdir(parents=True, exist_ok=False)
    model = FrozenModel(args.model, args.device)
    rows, inputs, streams = [], {name: [] for name in METHODS[:-1]}, []
    started = perf_counter()
    order = random.Random(85934)
    for case in cases:
        with closing(OnlineLearningSession(ScheduleMemory(), ":memory:")) as ledger:
            for notice in case["documents"]:
                ledger.apply(Feedback(**notice))
            measured, prompts = outcomes(case, ledger, case_order=order, rephrase=args.rephrase)
            rows.extend(measured)
            for name in inputs:
                inputs[name].extend(prompts[name])
            checksums = ledger.audit()
            if checksums[-1]["adapter_sha256"] != checksums[len(case["documents"]) - 1]["adapter_sha256"]:
                raise ValueError("rollback changed the original adapter contents")

        with closing(OnlineLearningSession(ScheduleMemory(), ":memory:")) as ledger:
            for notice in case["documents"]:
                ledger.apply(Feedback(**notice))
            result, timeline = asyncio.run(interrupt_during_output(ledger, case))
            streams.append({"id": case["id"], **result, "timeline": timeline})
    token_summary = {}
    for method, prompts in inputs.items():
        lengths = []
        for start in range(0, len(rows), 24):
            answers, batch_lengths = model.answer(prompts[start:start + 24])
            for row, answer in zip(rows[start:start + 24], answers, strict=True):
                row[method] = answer
            lengths.extend(batch_lengths)
        token_summary[method] = {"mean": sum(lengths) / len(lengths), "maximum": max(lengths)}
        print(method, sum(row[method] == row["expected"] for row in rows), len(rows), flush=True)
    write_json(args.output / "answers.json", rows)
    write_json(args.output / "streams.json", streams)
    report = {"split": args.split, "rephrase_each_stage": args.rephrase, "cases": len(cases), "cases_sha256": file_sha256(args.cases),
              "model_parameters": model.parameters, "model_sha256": MODEL_SHA256,
              "model_config_sha256": file_sha256(args.model / "config.json"),
              "tokenizer_sha256": file_sha256(args.model / "tokenizer.json"),
              "prompt_sha256": sha256(INSTRUCTION.encode()).hexdigest(),
              "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else 0,
              "input_tokens": token_summary, "seconds": perf_counter() - started,
              "methods": {name: count_results(rows, name) for name in METHODS},
              "full_state_rollback_exact": len(cases),
              "verified_software_streams": sum(item["passed"] for item in streams),
              "answers_sha256": file_sha256(args.output / "answers.json"),
              "streams_sha256": file_sha256(args.output / "streams.json"),
              "provenance": capture(("evaluation/schedule_correction_cases.py", "evaluation/schedule_correction_study.py",
                                     "runtime/schedule_memory.py", "runtime/online_learning.py", "runtime/duplex.py"))}
    write_json(args.output / "report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cases", "model", "output"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--split", choices=("development", "holdout"), default="holdout")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--rephrase", action="store_true", help="ask a different wording at each knowledge version")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
