"""Exercise retained live sessions on a matched, versioned feedback workload."""

import argparse
import asyncio
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import resource
from statistics import median
from time import perf_counter, time

from evaluation.timed_feedback_holdout import (
    FIXTURES, FixedRetrievalAdapter, ObservedLearningSession, has_claim, load_scenarios,
)
from runtime.continual_chat import ContinuousLearningChat
from runtime.online_learning import Feedback, OnlineLearningSession, question_messages
from runtime.scoped_learning import ScopedOnlineAdapter


ARMS = ("bm25", "scoped_lora")
DURATION_SECONDS = 10 * 3600
TIMEOUT = 90
SOURCE = "synthetic endurance replay"
RESUME_QUESTION = (
    "Write a numbered list of ten ways to label and organize a reading room's book "
    "donations. Give one short sentence per item."
)


def recording_state(directory, value):
    pending = directory / "status.json.part"
    pending.write_text(json.dumps({**value, "updated_epoch_seconds": time()}, indent=2) + "\n")
    pending.replace(directory / "status.json")


def commit_units(events, revision):
    return [
        row for row in events
        if row["kind"] == "output_committed" and row["generation_revision"] == revision
    ]


def committed_text(events, revision):
    return "".join(row["unit"] for row in commit_units(events, revision))


def stale_commits(events, obsolete_revision, received_at, clock_origin):
    return sum(clock_origin + row["at"] >= received_at for row in commit_units(events, obsolete_revision))


def verify_audit(rows, version):
    if len(rows) != version:
        raise ValueError("adapter version and audit length differ")
    previous = None
    for index, row in enumerate(rows, 1):
        if row["version"] != index or (previous is not None and row["before_sha256"] != previous):
            raise ValueError(f"adapter audit chain broke at version {index}")
        previous = row["adapter_sha256"]
    return previous


async def admit(ticket):
    return await asyncio.wait_for(ticket, TIMEOUT)


async def exercise_resume(chat):
    first = await admit(chat.ask(RESUME_QUESTION))
    original = first["revision"]
    await chat.runner.wait_event(
        lambda event: event["generation_revision"] == original
        and event["kind"] in ("output_committed", "generation_finished", "generation_failed")
        if "generation_revision" in event else False,
        timeout=TIMEOUT,
    )
    prefix = committed_text(chat.runner.journal, original)
    interrupted = await admit(chat.interrupt())
    resumed = await admit(chat.resume())
    await chat.flush(timeout=TIMEOUT)
    journal = chat.runner.journal
    resumed_text = committed_text(journal, resumed["revision"])
    calls = {
        row["identity"]: row for row in chat.model_calls
        if row["purpose"] == "answer" and row["identity"] in (original, resumed["revision"])
    }
    resume_call = calls.get(resumed["revision"], {})
    previous = calls.get(original, {})
    return {
        "prefix_characters": len(prefix),
        "same_committed_prefix": committed_text(journal, original) == prefix,
        "real_overlap": bool(previous and previous["started_at"] <= interrupted["received_at"] < previous["finished_at"]),
        "cooperative_stop": previous.get("interrupted", False),
        "passed_prefix": bool(prefix and resume_call.get("assistant_prefix") == prefix),
        "resumed": bool(resumed_text.strip()),
        "repeated_prefix": bool(prefix.strip() and resumed_text.lstrip().startswith(prefix.strip())),
        "stale_fragments": stale_commits(journal, original, interrupted["received_at"], chat.runner.started_at),
    }


async def run_pair_member(chat, learner, case, database, number, cycle_size):
    started = perf_counter()
    event_cursor = chat.runner.event_cursor
    sequence_start = chat.admissions[-1]["sequence"] + 1 if chat.admissions else 0
    prefix = case["id"] + ":"
    slot = prefix + case["slot"]
    independent_slot = prefix + case["later_slot"]
    old, new = case["original"], case["revised"]
    if (number // cycle_size) % 2:
        old, new = new, old
    bad = case["incorrect"]

    def update(label, value):
        return chat.feedback(Feedback(f"{number}:{label}", slot, case["training_question"], value, SOURCE))

    feedback_wait = 0
    receipts = []

    async def write(ticket):
        nonlocal feedback_wait
        result = await admit(ticket)
        feedback_wait += result["decided_at"] - result["received_at"]
        receipts.append(result["feedback"])
        return result

    await write(update("old", old))
    await chat.flush(timeout=TIMEOUT)
    learner.initial_stream_entered.clear()
    original = await admit(chat.ask(case["initial_question"], slot=slot))
    if not await asyncio.to_thread(learner.initial_stream_entered.wait, TIMEOUT):
        raise TimeoutError("the live model worker did not start decoding")
    change = await write(update("current", new))
    await chat.flush(timeout=TIMEOUT)

    background = await admit(chat.receive(case["background"]))
    await chat.flush(timeout=TIMEOUT)
    error = await write(update("error", bad))
    await chat.flush(timeout=TIMEOUT)
    unrelated = await write(chat.feedback(Feedback(
        f"{number}:other", independent_slot, case["later_question"], case["later_answer"], SOURCE,
    )))
    await chat.flush(timeout=TIMEOUT)
    undo = await write(chat.revoke(
        f"{number}:undo", target_id=f"{number}:error", source=SOURCE,
    ))
    await chat.flush(timeout=TIMEOUT)
    fresh = await admit(chat.receive(case["followup_question"]))
    await chat.flush(timeout=TIMEOUT)

    # An explicit answer at the end drains the model worker before the other arm runs.
    other = await admit(chat.ask(case["later_question"], slot=independent_slot))
    await chat.flush(timeout=TIMEOUT)
    resume = await exercise_resume(chat) if (number + 1) % cycle_size == 0 else None
    if event_cursor < chat.runner.oldest_event_cursor:
        raise RuntimeError("journal rolled past the start of one endurance episode")
    journal = chat.runner.journal[event_cursor - chat.runner.oldest_event_cursor:]
    revisions = {row["revision"] for row in chat.admissions if row["sequence"] >= sequence_start}
    input_calls = ("route", "feedback_scope")
    calls = [
        row for row in chat.model_calls
        if (row["identity"] >= sequence_start if row["purpose"] in input_calls else row["identity"] in revisions)
    ]
    answers = {row["identity"]: row for row in calls if row["purpose"] == "answer"}
    initial_call = answers.get(original["revision"], {})

    def content(stage, value, forbidden):
        revision = stage["revision"]
        displayed = committed_text(journal, revision)
        raw = answers.get(revision, {}).get("answer", "")
        first = commit_units(journal, revision)
        return {
            "visible_correct": has_claim(displayed, value, forbidden),
            "raw_correct": has_claim(raw, value, forbidden),
            "first_commit_seconds": (
                chat.runner.started_at + first[0]["at"] - stage["received_at"] if first else None
            ),
            "visible": displayed,
            "raw": raw,
        }

    active = set(undo["feedback"]["active_feedback_ids"])
    route_calls = [row["feedback_route"] for row in calls if row.get("feedback_route")]
    wrong_commit_count = stale_commits(
        journal, original["revision"], change["received_at"], chat.runner.started_at,
    )
    model_errors = sum(row["kind"] in ("generation_failed", "stream_cleanup_failed") for row in journal)
    return {
        "case": case["id"],
        "old_decode_overlap": bool(initial_call and initial_call["started_at"] <=
                                   change["received_at"] < initial_call["finished_at"]),
        "stale_fragments": wrong_commit_count,
        "background_silent": background["route"] == "listen" and not committed_text(journal, background["revision"]),
        "independent_silent": unrelated["route"] == "listen" and not committed_text(journal, unrelated["revision"]),
        "revocation_preserved_other_feedback": (
            f"{number}:error" not in active and {f"{number}:current", f"{number}:other"} <= active
        ),
        "answers": {
            "change": content(change, new, (old, bad)),
            "erroneous_feedback": content(error, bad, (old, new)),
            "undo": content(undo, new, (old, bad)),
            "natural_query": content(fresh, new, (old, bad)),
            "independent_query": content(other, case["later_answer"], ()),
        },
        "resume": resume,
        "generation_errors": model_errors,
        "inference_calls": sum(row.get("model_calls", 1) for row in calls)
        + sum(row["model_calls"] for row in route_calls),
        "inference_tokens": sum(row["input_tokens"] + row["output_tokens"] for row in (*calls, *route_calls)),
        "training_steps": sum(row["training"]["steps"] for row in receipts),
        "training_input_tokens": sum(row["training"].get("training_input_tokens", 0) for row in receipts),
        "training_target_tokens": sum(row["training"].get("training_target_tokens", 0) for row in receipts),
        "feedback_wait_seconds": feedback_wait,
        "elapsed_seconds": perf_counter() - started,
        "adapter_version": learner.version,
        "ledger_bytes": database.stat().st_size,
        "output_characters": chat.runner.committed_end_offset,
        "retained_output_characters": len(chat.runner.output),
        "retained_events": len(chat.runner.journal),
        "oldest_event_cursor": chat.runner.oldest_event_cursor,
    }


def reopen_adapter(adapter, database, previous_version, previous_hash, case):
    with_ledger = OnlineLearningSession(adapter, database)
    try:
        audit = with_ledger.audit()
        checksum = verify_audit(audit, previous_version)
        if with_ledger.version != previous_version or checksum != previous_hash:
            raise ValueError("restored adapter does not match its final audit receipt")
        answer, metrics = with_ledger.generate(
            question_messages(case["later_question"]), question=case["later_question"], max_new_tokens=48,
        )
        return {
            "version": with_ledger.version, "sha256": checksum,
            "held_answer": answer, "held_answer_correct": has_claim(answer, case["later_answer"], ()),
            "input_tokens": metrics["input_tokens"], "output_tokens": metrics["output_tokens"],
        }
    finally:
        with_ledger.close()


def aggregate(episodes):
    counts = Counter()
    timings = {}
    for row in episodes:
        for name in ("old_decode_overlap", "background_silent", "independent_silent",
                     "revocation_preserved_other_feedback", "stale_fragments", "generation_errors",
                     "inference_calls", "inference_tokens", "training_steps", "training_input_tokens",
                     "training_target_tokens"):
            counts[name] += row[name]
        for phase, data in row["answers"].items():
            counts[f"{phase}_visible_correct"] += data["visible_correct"]
            counts[f"{phase}_raw_correct"] += data["raw_correct"]
            if data["first_commit_seconds"] is not None:
                timings.setdefault(phase, []).append(data["first_commit_seconds"])
        if row["resume"] is not None:
            counts["resume_probes"] += 1
            for name in ("same_committed_prefix", "real_overlap", "cooperative_stop",
                         "passed_prefix", "resumed", "repeated_prefix", "stale_fragments"):
                counts[f"resume_{name}"] += row["resume"][name]
    return {
        "episodes": len(episodes), "counts": dict(counts),
        "feedback_wait_seconds": sum(row["feedback_wait_seconds"] for row in episodes),
        "service_seconds": sum(row["elapsed_seconds"] for row in episodes),
        "median_first_commit_seconds": {name: median(samples) for name, samples in timings.items()},
        "first_commit_samples": {name: len(samples) for name, samples in timings.items()},
        "max_ledger_bytes": max(row["ledger_bytes"] for row in episodes),
        "final_output_characters": episodes[-1]["output_characters"],
        "retained_output_characters": episodes[-1]["retained_output_characters"],
        "final_oldest_event_cursor": episodes[-1]["oldest_event_cursor"],
        "peak_retained_events": max(row["retained_events"] for row in episodes),
    }


async def exercise(model, cases, directory, args):
    import torch

    adapters = {"bm25": FixedRetrievalAdapter(model), "scoped_lora": ScopedOnlineAdapter(model)}
    databases = {arm: directory / f"{arm}.sqlite3" for arm in ARMS}
    sessions = {}
    chats = {}
    episodes = {arm: [] for arm in ARMS}
    last_case = None
    started = perf_counter()
    if model.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(model.device)
    try:
        for arm in ARMS:
            learner = ObservedLearningSession(adapters[arm], databases[arm])
            sessions[arm] = learner
            chats[arm] = ContinuousLearningChat(learner, stream_answers=True, answer_tokens=96)
        with (directory / "episodes.jsonl").open("x", encoding="utf-8", buffering=1) as stream:
            pair = 0
            while pair == 0 or (
                perf_counter() - started < args.duration_seconds
                and (args.pair_limit is None or pair < args.pair_limit)
            ):
                last_case = cases[pair % len(cases)]
                for arm in (ARMS if pair % 2 == 0 else ARMS[::-1]):
                    result = await run_pair_member(
                        chats[arm], sessions[arm], last_case, databases[arm], pair, len(cases),
                    )
                    stream.write(json.dumps({"pair": pair, "arm": arm, **result}, ensure_ascii=False, allow_nan=False) + "\n")
                    episodes[arm].append(result)
                pair += 1
                recording_state(directory, {
                    "phase": "running", "complete_pairs": pair,
                    "workload_seconds": perf_counter() - started,
                    "last_case": last_case["id"], "pid": args.pid,
                })
    finally:
        try:
            await asyncio.gather(*(chat.close() for chat in chats.values()))
        finally:
            for learner in sessions.values():
                learner.close()
    workload_seconds = perf_counter() - started
    results = {}
    for arm in ARMS:
        data = aggregate(episodes[arm])
        with_ledger = OnlineLearningSession(adapters[arm], databases[arm])
        try:
            version = with_ledger.version
            checksum = verify_audit(with_ledger.audit(), version)
        finally:
            with_ledger.close()
        if version != episodes[arm][-1]["adapter_version"]:
            raise ValueError("live output and independently reopened ledger disagree")
        data["reopened"] = reopen_adapter(adapters[arm], databases[arm], version, checksum, last_case)
        results[arm] = data
    return {
        "workload_seconds": workload_seconds, "completed_pairs": len(episodes[ARMS[0]]),
        "arms": results,
        "peak_process_rss_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "peak_torch_cuda_bytes": (
            torch.cuda.max_memory_allocated(model.device) if model.device.type == "cuda" else None
        ),
    }


def main():
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--duration-seconds", type=int, default=DURATION_SECONDS)
    parser.add_argument("--pair-limit", type=int)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.duration_seconds < 1 or (args.pair_limit is not None and args.pair_limit < 1):
        parser.error("duration and optional pair limit must be positive")
    args.pid = os.getpid()

    from evaluation.local_qwen_adapter import LocalQwenAdapter
    from evaluation.provenance import capture
    from models.qwen_online_adapter import OnlineLoraConfig, QwenOnlineAdapter

    directory = args.output_dir
    directory.mkdir(parents=True, exist_ok=False)
    recording_state(directory, {"phase": "loading", "pid": args.pid})
    try:
        data = FIXTURES.read_bytes()
        cases = load_scenarios(data)
        provenance = capture([
            "evaluation/continual_online_endurance.py", "evaluation/timed_feedback_holdout.py",
            "evaluation/local_qwen_adapter.py", "models/qwen_online_adapter.py",
            "runtime/continual_chat.py", "runtime/continuous.py", "runtime/online_learning.py",
            "runtime/scoped_learning.py", "evaluation/alias_retrieval.py",
        ])
        if provenance["git_status"]:
            raise ValueError("run the experiment from a clean checkout, with results outside it")
        base = LocalQwenAdapter(args.model_dir, device=args.device, dtype="float16" if args.device.startswith("cuda") else "float32")
        config = OnlineLoraConfig(epochs=8)
        model = QwenOnlineAdapter(base, config)
        recording_state(directory, {"phase": "running", "complete_pairs": 0, "workload_seconds": 0, "pid": args.pid})
        results = asyncio.run(exercise(model, cases, directory, args))
        report = {
            "format": "pbslm.continual_online_endurance.v1",
            "scope": "Repeated synthetic traffic measures long-session stability. Quality on these repeats is diagnostic.",
            "duration_requested_seconds": args.duration_seconds, "pair_limit": args.pair_limit,
            "fixture_sha256": hashlib.sha256(data).hexdigest(),
            "checkpoint_files_sha256": base.file_hashes, "lora": asdict(config),
            "provenance": provenance, **results,
        }
        with (directory / "summary.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        recording_state(directory, {"phase": "finished", "pid": args.pid, "complete_pairs": results["completed_pairs"],
                                    "workload_seconds": results["workload_seconds"]})
    except BaseException as error:
        recording_state(directory, {"phase": "failed", "pid": args.pid, "error": f"{type(error).__name__}: {error}"})
        raise


if __name__ == "__main__":
    main()
