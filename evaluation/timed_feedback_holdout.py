"""Replay timed held-out feedback conversations through the actual streaming runtime."""

import argparse
import asyncio
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import tempfile
from threading import Event
from time import perf_counter
from unicodedata import normalize

from evaluation.alias_retrieval import rank_context
from runtime.continual_chat import ContinuousLearningChat
from runtime.online_learning import Feedback, OnlineLearningSession
from runtime.scoped_learning import ScopedOnlineAdapter


FIXTURES = Path(__file__).resolve().parent / "fixtures" / "timed_feedback_holdout_v1.json"
ARMS = ("bm25", "scoped_lora")
TIMEOUT = 45
ANSWER_TOKENS = 48


def load_scenarios(data):
    fixture = json.loads(data)
    if fixture["format"] != "pbslm.timed_feedback_holdout.v1":
        raise ValueError("invalid timed feedback fixture version")
    scenarios = fixture["scenarios"]
    if not scenarios or len({row["id"] for row in scenarios}) != len(scenarios):
        raise ValueError("expected distinct scenario IDs")
    for row in scenarios:
        questions = (row["training_question"], row["initial_question"], row["followup_question"])
        if len(set(questions)) != 3:
            raise ValueError("trained and assessed question surfaces must differ")
        values = (row["original"], row["revised"], row["incorrect"], row["text_replacement"])
        if len(set(values)) != 4 or not all(value.strip() for value in values):
            raise ValueError("distinct nonempty values required")
        if any(value in question for question in questions for value in values):
            raise ValueError("an assessment or training question contains a target value")
    return scenarios


def public_events(case):
    """Only project the ingress data that has arrived, without scoring annotations."""
    source = "synthetic-confirmed-desk"

    def notice(event_id, value):
        return Feedback(event_id, case["slot"], case["training_question"], value, source)

    return (
        ("initial_feedback", "feedback", notice("initial", case["original"])),
        ("start_question", "ask", (case["initial_question"], case["slot"])),
        ("inflight_update", "feedback", notice("current", case["revised"])),
        ("background", "receive", case["background"]),
        ("erroneous_feedback", "feedback", notice("bad", case["incorrect"])),
        ("independent_feedback", "feedback", Feedback(
            "independent", case["later_slot"], case["later_question"], case["later_answer"], source,
        )),
        ("revoke_error", "revoke", ("undo-bad", "bad", "synthetic-verified-revocation")),
        ("natural_query", "receive", case["followup_question"]),
        ("natural_update", "receive", case["natural_revision"]),
    )


class FixedRetrievalAdapter:
    """Persist the same active feedback and put two BM25 matches in the frozen prompt."""

    def __init__(self, model):
        self.model = model
        self.fingerprint = f"pbslm.timed.bm25.v1:{model.fingerprint}"
        self.active = ()
        self.initial_weights = self.checkpoint()

    def checkpoint(self):
        return json.dumps([asdict(record) for record in self.active], ensure_ascii=False).encode()

    def restore(self, weights):
        self.active = tuple(Feedback(**row) for row in json.loads(weights))

    def fit(self, examples):
        self.active = tuple(examples)
        return {"steps": 0, "active_records": len(self.active)}

    def _retrieve(self, question, messages):
        records = [
            {"event_id": record.event_id, "source_tick": index, "deliver_after_ms": index,
             "kind": "observation", "text": f"Q: {record.question}\nA: {record.answer}"}
            for index, record in enumerate(self.active)
        ]
        selected = rank_context(records, question, limit=2) if question else []
        if selected:
            evidence = "\n".join(row["text"] for row in selected)
            messages = [
                *messages[:-1], {**messages[-1], "content": (
                    f"Confirmed observations, in arrival order:\n{evidence}\n\n{messages[-1]['content']}"
                )},
            ]
        return messages, [row["event_id"] for row in selected]

    def generate_for(self, question, messages, *, max_new_tokens):
        messages, ids = self._retrieve(question, messages)
        answer, metrics = self.generate_frozen(messages, max_new_tokens=max_new_tokens)
        return answer, {**metrics, "evidence_ids": ids}

    def generate(self, messages, *, max_new_tokens):
        return self.generate_frozen(messages, max_new_tokens=max_new_tokens)

    def generate_frozen(self, messages, *, max_new_tokens):
        return self.model.generate_frozen(messages, max_new_tokens=max_new_tokens)

    def generate_stream(self, messages, *, max_new_tokens, on_text, stop_event, question=None,
                        answer_prefix=""):
        messages, ids = self._retrieve(question, messages)
        answer, metrics = self.model.generate_frozen_stream(
            messages, max_new_tokens=max_new_tokens, on_text=on_text,
            stop_event=stop_event, answer_prefix=answer_prefix,
        )
        return answer, {**metrics, "evidence_ids": ids}


class ObservedLearningSession(OnlineLearningSession):
    """Give the replay a real worker-entry signal and keep the runtime policy unchanged."""

    def __init__(self, adapter, path):
        super().__init__(adapter, path)
        self.initial_stream_entered = Event()

    def generate_stream(self, messages, **options):
        self.initial_stream_entered.set()
        return super().generate_stream(messages, **options)


async def run_scenario(adapter, case, database):
    learner = ObservedLearningSession(adapter, database)
    chat = ContinuousLearningChat(learner, stream_answers=True, answer_tokens=ANSWER_TOKENS)
    stages = {}
    started = perf_counter()
    try:
        for stage, operation, data in public_events(case):
            if stage == "inflight_update":
                if not await asyncio.to_thread(learner.initial_stream_entered.wait, TIMEOUT):
                    raise TimeoutError("initial answer worker did not enter streaming")
            submitted = perf_counter()
            if operation == "feedback":
                ticket = chat.feedback(data)
            elif operation == "ask":
                ticket = chat.ask(data[0], slot=data[1])
            elif operation == "revoke":
                ticket = chat.revoke(data[0], target_id=data[1], source=data[2])
            else:
                ticket = chat.receive(data)
            receipt = await asyncio.wait_for(ticket, TIMEOUT)
            stages[stage] = {"admission": receipt, "submitted_at": submitted,
                             "admitted_at": perf_counter()}
            if stage != "start_question":
                await chat.flush(timeout=TIMEOUT)
            stages[stage]["barrier_returned_at"] = perf_counter()
    finally:
        try:
            await chat.close()
        finally:
            events = chat.runner.journal
            calls = list(chat.model_calls)
            deliveries = list(chat.deliveries)
            audit = learner.audit()
            learner.close()
    return {
        "stages": stages, "journal": events, "calls": calls, "deliveries": deliveries,
        "learning_audit": audit, "runner_started_at": chat.runner.started_at,
        "elapsed_seconds": perf_counter() - started, "ledger_bytes": database.stat().st_size,
    }


def _normalized(text):
    return " ".join(normalize("NFKC", text).casefold().split())


def contains_value(text, expected):
    value = re.escape(_normalized(expected))
    pattern = rf"(?<![a-z0-9]){value}(?![a-z0-9])" if expected.isascii() else value
    return re.search(pattern, _normalized(text)) is not None


def has_claim(text, expected, forbidden):
    """Conservative value check, with duplicate/conflicting labels scored separately."""
    return contains_value(text, expected) and not any(contains_value(text, value) for value in forbidden)


def _withdrawal(text):
    return any(marker in _normalized(text) for marker in
               ("withdraw", "correction", "previous answer was", "更正", "撤回", "作废"))


def score_scenario(case, trace):
    stages = trace["stages"]
    calls = {call["identity"]: call for call in trace["calls"] if call["purpose"] == "answer"}
    commits = {}
    for row in trace["journal"]:
        if row["kind"] == "output_committed":
            commits.setdefault(row["generation_revision"], []).append(row)
    known_values = [case[key] for key in ("original", "revised", "incorrect", "text_replacement")]

    def revision(name):
        return stages[name]["admission"]["revision"]

    def text(name):
        return "".join(row["unit"] for row in commits.get(revision(name), ()))

    def correctly_claims(output, expected):
        return has_claim(output, expected, [value for value in known_values if value != expected])

    def latency(name):
        emitted = commits.get(revision(name), ())
        if not emitted:
            return None
        received = stages[name]["admission"]["received_at"]
        return trace["runner_started_at"] + emitted[0]["at"] - received

    outdated = calls.get(revision("start_question"))
    arrived = stages["inflight_update"]["admission"]["received_at"]
    during_decode = bool(outdated and outdated["started_at"] <= arrived < outdated["finished_at"])
    stale = sum(
        trace["runner_started_at"] + row["at"] >= arrived
        for row in commits.get(revision("start_question"), ())
    )
    old_before = [row for row in commits.get(revision("start_question"), ())
                  if trace["runner_started_at"] + row["at"] < arrived]
    goals = {
        "inflight_update": case["revised"],
        "erroneous_feedback": case["incorrect"],
        "revoke_error": case["revised"],
        "natural_query": case["revised"],
        "natural_update": case["text_replacement"],
    }
    content = {}
    for name, expected in goals.items():
        delivered = text(name)
        raw = calls.get(revision(name), {}).get("answer", "")
        content[name] = {
            "delivered_correct": correctly_claims(delivered, expected),
            "raw_answer_correct": correctly_claims(raw, expected),
            "explicit_withdrawal": _withdrawal(delivered),
            "first_commit_seconds": latency(name),
        }
    audit = {item["action"]["event_id"]: item for item in trace["learning_audit"]}
    check = {
        "inflight_admission_overlap": during_decode,
        "inflight_update_before_any_output": during_decode and not old_before,
        "no_stale_output_after_ingress": stale == 0,
        "scheduled_stale_generation_cancelled": any(
            row["kind"] == "generation_cancelled" and row["generation_revision"] == revision("start_question")
            for row in trace["journal"]
        ),
        "background_kept_silent": stages["background"]["admission"]["route"] == "listen" and not text("background"),
        "independent_feedback_kept_silent": (
            stages["independent_feedback"]["admission"]["route"] == "listen" and not text("independent_feedback")
        ),
        "error_record_removed_without_losing_later_feedback": (
            set(audit["undo-bad"]["active_feedback_ids"]) == {"current", "independent"}
        ),
        "postcommit_repair_followed_feedback": (
            content["erroneous_feedback"]["delivered_correct"] and content["erroneous_feedback"]["explicit_withdrawal"]
        ),
        "postcommit_repair_followed_revocation": (
            content["revoke_error"]["delivered_correct"] and content["revoke_error"]["explicit_withdrawal"]
        ),
        "model_chose_to_answer_natural_question": stages["natural_query"]["admission"]["route"] == "speak",
        "model_chose_to_revise_natural_update": stages["natural_update"]["admission"]["route"] == "revise",
        "no_generation_errors": not any(row["kind"] in ("generation_failed", "stream_cleanup_failed")
                                        for row in trace["journal"]),
    }
    return {"checks": check, "answers": content, "stale_fragments_after_ingress": stale,
            "earlier_fragments_before_update": len(old_before)}


def summarize(rows, peak_cuda):
    summaries = {}
    for arm in peak_cuda:
        selected = [row for row in rows if row["arm"] == arm]
        checks = selected[0]["scores"]["checks"]
        phases = selected[0]["scores"]["answers"]
        calls = [call for row in selected for call in row["trace"]["calls"]]
        audits = [item["training"] for row in selected for item in row["trace"]["learning_audit"]]
        routes = [call["feedback_route"] for call in calls if call.get("feedback_route")]
        results = {}
        for name in phases:
            scores = [row["scores"]["answers"][name] for row in selected]
            delays = [entry["first_commit_seconds"] for entry in scores if entry["first_commit_seconds"] is not None]
            results[name] = {
                "delivered_correct": sum(entry["delivered_correct"] for entry in scores),
                "raw_answer_correct": sum(entry["raw_answer_correct"] for entry in scores),
                "median_first_commit_seconds": median(delays) if delays else None,
                "first_commit_observations": len(delays),
            }
        summaries[arm] = {
            "scenarios": len(selected),
            "checks": {name: sum(row["scores"]["checks"][name] for row in selected) for name in checks},
            "answers": results,
            "resources": {
                "model_calls": sum(row.get("model_calls", 1) for row in calls)
                + sum(row["model_calls"] for row in routes),
                "inference_tokens": sum(row["input_tokens"] + row["output_tokens"] for row in (*calls, *routes)),
                "training_steps": sum(row.get("steps", 0) for row in audits),
                "training_input_tokens": sum(row.get("training_input_tokens", 0) for row in audits),
                "training_target_tokens": sum(row.get("training_target_tokens", 0) for row in audits),
                "feedback_wait_seconds": sum(
                    stage["admitted_at"] - stage["submitted_at"]
                    for row in selected for stage in row["trace"]["stages"].values()
                    if stage["admission"]["feedback"] is not None
                ),
                "max_ledger_bytes": max(row["trace"]["ledger_bytes"] for row in selected),
                "peak_torch_cuda_allocated_bytes": peak_cuda[arm],
            },
        }
    return summaries


async def run_arms(model, scenarios, arms):
    import torch

    peak_cuda, rows = {}, []
    for arm in arms:
        model.restore(model.initial_weights)
        if model.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(model.device)
        adapter = ScopedOnlineAdapter(model) if arm == "scoped_lora" else FixedRetrievalAdapter(model)
        with tempfile.TemporaryDirectory() as directory:
            for case in scenarios:
                adapter.restore(adapter.initial_weights)
                trace = await run_scenario(adapter, case, Path(directory) / f"{case['id']}.sqlite")
                scores = score_scenario(case, trace)
                rows.append({"arm": arm, "scenario": case["id"], "trace": trace, "scores": scores})
                print(json.dumps({"progress": arm, "scenario": case["id"], "checks": scores["checks"]}), flush=True)
        peak_cuda[arm] = torch.cuda.max_memory_allocated(model.device) if model.device.type == "cuda" else None
    return rows, summarize(rows, peak_cuda)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, default=FIXTURES)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    parser.add_argument("--reverse-arms", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")

    import peft
    import transformers

    from evaluation.local_qwen_adapter import LocalQwenAdapter
    from evaluation.provenance import capture
    from models.qwen_online_adapter import OnlineLoraConfig, QwenOnlineAdapter

    data = args.fixtures.read_bytes()
    scenarios = load_scenarios(data)
    base = LocalQwenAdapter(args.model_dir, device=args.device, dtype=args.dtype)
    config = OnlineLoraConfig(epochs=8)
    adapter = QwenOnlineAdapter(base, config)
    arms = ARMS[::-1] if args.reverse_arms else ARMS
    rows, totals = asyncio.run(run_arms(adapter, scenarios, arms))
    report = {
        "format": "pbslm.timed_feedback_compare.v1",
        "fixture_sha256": hashlib.sha256(data).hexdigest(),
        "checkpoint_files_sha256": base.file_hashes,
        "config": {"arms": arms, "lora": asdict(config), "answer_tokens": ANSWER_TOKENS,
                   "dtype": args.dtype, "device": str(adapter.device),
                   "transformers": transformers.__version__, "peft": peft.__version__},
        "provenance": capture([
            "evaluation/timed_feedback_holdout.py", "evaluation/local_qwen_adapter.py",
            "evaluation/alias_retrieval.py", "runtime/continual_chat.py", "runtime/continuous.py",
            "runtime/online_learning.py", "runtime/scoped_learning.py", "models/qwen_online_adapter.py",
        ]),
        "summary": totals,
        "scenarios": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(totals, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
