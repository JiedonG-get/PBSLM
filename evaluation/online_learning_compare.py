"""Compare prompt memory and online LoRA on chronological feedback streams."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import tempfile
import time

from evaluation.alias_retrieval import rank_context
from evaluation.score_continuous_memory import normalize_answer
from runtime.online_learning import Feedback, OnlineLearningSession, active_feedback, question_messages
from runtime.scoped_learning import ROUTERS, ScopedOnlineAdapter, route_feedback


ARMS = ("frozen", "explicit_state", "bm25", "lora")
ADDITIONAL_ARMS = ("routed_state", "scoped_lora")
DEFAULT_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "online_learning_dev_v1.json"


def load_fixture(data):
    fixture = json.loads(data)
    if fixture["format"] != "pbslm.online_learning.v1" or not fixture["streams"]:
        raise ValueError("expected nonempty v1 feedback streams")
    stream_ids = set()
    for stream in fixture["streams"]:
        if stream["id"] in stream_ids:
            raise ValueError("duplicate stream ID")
        stream_ids.add(stream["id"])
        event_ids, training_questions, questions, actions = set(), set(), set(), []
        for event in stream["events"]:
            if event["event_id"] in event_ids:
                raise ValueError("duplicate event ID within a stream")
            event_ids.add(event["event_id"])
            match event["operation"]:
                case "apply":
                    actions.append(event)
                    training_questions.add(normalized(event["question"]))
                case "revoke":
                    actions.append(event)
                case "query":
                    questions.add(normalized(event["question"]))
                    if not event["answers"] or any(not normalized(answer) for answer in event["answers"]):
                        raise ValueError("query requires nonempty reference answers")
                    for field in ("content_patterns", "bad_content_patterns"):
                        patterns = event.get(field, [])
                        if not isinstance(patterns, list) or any(
                            not isinstance(pattern, str) or not pattern for pattern in patterns
                        ):
                            raise ValueError(f"invalid {field}")
                        for pattern in patterns:
                            re.compile(pattern)
                case _:
                    raise ValueError("unknown fixture event")
        if not questions or training_questions & questions:
            raise ValueError("queries must be nonempty and distinct from the training questions")
        active_feedback(actions)
    return fixture


def public_streams(fixture):
    visible_keys = {
        "query": ("operation", "event_id", "question"),
        "apply": ("operation", "event_id", "slot", "question", "answer", "source"),
        "revoke": ("operation", "event_id", "target_id", "source"),
    }
    return [
        {"id": stream["id"], "events": [
            {key: event[key] for key in visible_keys[event["operation"]]} for event in stream["events"]
        ]}
        for stream in fixture["streams"]
    ]


def evidence_for(arm, actions, question, limit):
    if arm not in ("explicit_state", "bm25"):
        return "", []
    active = active_feedback(actions)
    rows = [
        {"event_id": record.event_id, "source_tick": index, "deliver_after_ms": index,
         "kind": "observation", "text": f"Q: {record.question}\nA: {record.answer}"}
        for index, record in enumerate(active)
    ]
    if arm == "bm25":
        rows = rank_context(rows, question, limit=limit)
    return "\n".join(row["text"] for row in rows), [row["event_id"] for row in rows]


def normalized(text):
    return " ".join(normalize_answer(text).casefold().split())


def content_matches(answer, patterns):
    return any(re.fullmatch(pattern, answer) is not None for pattern in patterns)


def score(fixture, predictions, arms=ARMS):
    gold = {
        (stream["id"], event["event_id"]): event
        for stream in fixture["streams"] for event in stream["events"] if event["operation"] == "query"
    }
    by_arm = {}
    for arm in arms:
        rows = [row for row in predictions if row["arm"] == arm]
        indexed = {(row["stream_id"], row["event_id"]): row for row in rows}
        if len(indexed) != len(rows) or indexed.keys() != gold.keys():
            raise ValueError(f"incomplete or duplicate query predictions for {arm}")
        cases = {}
        content_cases = {}
        old_behavior = {}
        wrong_accepted = 0
        wrong_accepted_content = 0
        for key, event in gold.items():
            answer = normalized(indexed[key]["answer"])
            hit = answer in {normalized(value) for value in event["answers"]}
            content_hit = hit or content_matches(answer, event.get("content_patterns", ()))
            case = cases.setdefault(event["case"], {"exact": 0, "items": 0})
            case["exact"] += hit
            case["items"] += 1
            content = content_cases.setdefault(event["case"], {"correct": 0, "items": 0})
            content["correct"] += content_hit
            content["items"] += 1
            if "bad_answer" in event:
                exact_bad = answer == normalized(event["bad_answer"])
                wrong_accepted += exact_bad
                wrong_accepted_content += exact_bad or content_matches(
                    answer, event.get("bad_content_patterns", ()),
                )
            if event["case"] in ("anchor_before", "anchor_after"):
                old_behavior.setdefault((key[0], event["question"]), {})[event["case"]] = (hit, content_hit)
        anchor_pairs = [pair for pair in old_behavior.values() if len(pair) == 2]
        by_arm[arm] = {
            "exact": sum(case["exact"] for case in cases.values()),
            "items": len(rows),
            "by_case": cases,
            "content_correct": sum(case["correct"] for case in content_cases.values()),
            "by_case_content": content_cases,
            "bad_feedback_answered_exactly": wrong_accepted,
            "wrong_value_answered_including_format_variants": wrong_accepted_content,
            "anchor_pairs": len(anchor_pairs),
            "anchors_correct_at_start": sum(pair["anchor_before"][0] for pair in anchor_pairs),
            "anchors_correct_then_lost": sum(
                pair["anchor_before"][0] and not pair["anchor_after"][0] for pair in anchor_pairs
            ),
            "anchors_content_correct_at_start": sum(pair["anchor_before"][1] for pair in anchor_pairs),
            "anchors_content_correct_then_lost": sum(
                pair["anchor_before"][1] and not pair["anchor_after"][1] for pair in anchor_pairs
            ),
        }
    return by_arm


def run_stream(adapter, arm, stream, database, *, retrieval_limit, query_tokens, router):
    session = OnlineLearningSession(adapter, database) if arm in ("lora", "scoped_lora") else None
    actions, predictions, updates = [], [], []
    try:
        for event in stream["events"]:
            identity = {"arm": arm, "stream_id": stream["id"], "event_id": event["event_id"]}
            operation = event["operation"]
            if operation == "query":
                started = time.perf_counter()
                question = event["question"]
                evidence, selected = evidence_for(arm, actions, question, retrieval_limit)
                route = None
                if arm == "routed_state":
                    record, route = route_feedback(
                        adapter, question, active_feedback(actions), method=router,
                    )
                    if record is not None:
                        evidence = f"Q: {record.question}\nA: {record.answer}"
                        selected = [record.event_id]
                messages = question_messages(question, evidence)
                if session is None:
                    answer, metrics = adapter.generate_frozen(messages, max_new_tokens=query_tokens)
                else:
                    answer, metrics = session.generate(messages, max_new_tokens=query_tokens, question=question)
                if route is not None:
                    metrics = {**metrics, "feedback_route": route}
                predictions.append({
                    **identity, "answer": answer, "evidence_ids": selected,
                    "service_seconds": time.perf_counter() - started, **metrics,
                })
            elif arm != "frozen":
                started = time.perf_counter()
                actions.append(event)
                if session is None:
                    receipt = {"active_feedback_ids": [row.event_id for row in active_feedback(actions)]}
                elif operation == "apply":
                    receipt = session.apply(Feedback(**{
                        key: value for key, value in event.items() if key != "operation"
                    }))
                else:
                    receipt = session.revoke(event["event_id"], target_id=event["target_id"],
                                             source=event["source"])
                updates.append({**identity, **receipt, "service_seconds": time.perf_counter() - started})
        storage = database.stat().st_size if session is not None else len(
            json.dumps(actions, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ) if actions else 0
        return predictions, updates, storage
    finally:
        if session is not None:
            session.close()


def compare(adapter, streams, arms, *, retrieval_limit, query_tokens, router="pairwise"):
    import torch

    predictions, updates, resources = [], [], {}
    for arm in arms:
        adapter.restore(adapter.initial_weights)
        candidate = ScopedOnlineAdapter(adapter, router=router) if arm == "scoped_lora" else adapter
        device = adapter.device
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        arm_rows, arm_updates, storage = [], [], []
        with tempfile.TemporaryDirectory() as directory:
            for index, stream in enumerate(streams):
                if arm in ("lora", "scoped_lora"):
                    candidate.restore(candidate.initial_weights)
                rows, receipts, size = run_stream(
                    candidate, arm, stream, Path(directory) / f"{index}.sqlite3",
                    retrieval_limit=retrieval_limit, query_tokens=query_tokens, router=router,
                )
                arm_rows.extend(rows)
                arm_updates.extend(receipts)
                storage.append(size)
        predictions.extend(arm_rows)
        updates.extend(arm_updates)
        routes = [row["feedback_route"] for row in arm_rows if "feedback_route" in row]
        route_tokens = sum(row["input_tokens"] + row["output_tokens"] for row in routes)
        resources[arm] = {
            "query_tokens": route_tokens + sum(row["input_tokens"] + row["output_tokens"] for row in arm_rows),
            "routing_tokens": route_tokens,
            "routing_model_calls": sum(row["model_calls"] for row in routes),
            "routing_seconds": sum(row["service_seconds"] for row in routes),
            "query_service_seconds": sum(row["service_seconds"] for row in arm_rows),
            "median_query_seconds": median(row["service_seconds"] for row in arm_rows),
            "max_query_seconds": max(row["service_seconds"] for row in arm_rows),
            "update_seconds": sum(row["service_seconds"] for row in arm_updates),
            "training_steps": sum(row.get("training", {}).get("steps", 0) for row in arm_updates),
            "training_input_tokens": sum(
                row.get("training", {}).get("training_input_tokens", 0) for row in arm_updates
            ),
            "training_target_tokens": sum(
                row.get("training", {}).get("training_target_tokens", 0) for row in arm_updates
            ),
            "max_persisted_bytes": max(storage),
            "peak_active_adapter_weight_bytes": max(
                (row.get("training", {}).get("active_weight_bytes", 0) for row in arm_updates),
                default=0,
            ),
            "peak_process_torch_cuda_allocated_bytes": (
                torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
            ),
        }
    return predictions, updates, resources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--retrieval-limit", type=int, default=2)
    parser.add_argument("--query-tokens", type=int, default=20)
    parser.add_argument("--reverse-arms", action="store_true")
    parser.add_argument("--arms", choices=ARMS + ADDITIONAL_ARMS, nargs="+", default=ARMS)
    parser.add_argument("--router", choices=ROUTERS, default="pairwise")
    args = parser.parse_args()
    if args.output.exists() or args.retrieval_limit < 1 or not 1 <= args.query_tokens <= 256:
        parser.error("require a new output path, positive retrieval limit and query budget in 1..256")
    if len(set(args.arms)) != len(args.arms):
        parser.error("comparison arms must be unique")

    import peft
    import transformers
    from evaluation.local_qwen_adapter import LocalQwenAdapter
    from evaluation.provenance import capture
    from models.qwen_online_adapter import OnlineLoraConfig, QwenOnlineAdapter

    source = args.fixtures.read_bytes()
    fixture = load_fixture(source)
    base = LocalQwenAdapter(args.model_dir, device=args.device, dtype=args.dtype)
    config = OnlineLoraConfig(
        epochs=args.epochs, learning_rate=args.learning_rate, rank=args.rank, seed=args.seed,
    )
    adapter = QwenOnlineAdapter(base, config)
    arms = args.arms[::-1] if args.reverse_arms else args.arms
    predictions, updates, resources = compare(
        adapter, public_streams(fixture), arms, retrieval_limit=args.retrieval_limit,
        query_tokens=args.query_tokens, router=args.router,
    )
    outcomes = score(fixture, predictions, arms)
    report = {
        "format": "pbslm.online_learning_compare.v1",
        "scope": fixture["scope"],
        "fixture_sha256": hashlib.sha256(source).hexdigest(),
        "checkpoint_files_sha256": base.file_hashes,
        "config": {
            "arms": arms, "lora": asdict(config), "dtype": args.dtype, "device": str(adapter.device),
            "retrieval_limit": args.retrieval_limit, "query_tokens": args.query_tokens, "router": args.router,
            "transformers": transformers.__version__, "peft": peft.__version__,
        },
        "scores": outcomes,
        "resources": resources,
        "predictions": predictions,
        "updates": updates,
        "provenance": capture([
            "evaluation/online_learning_compare.py", "evaluation/local_qwen_adapter.py",
            "evaluation/alias_retrieval.py", "evaluation/score_continuous_memory.py",
            "models/qwen_online_adapter.py", "runtime/online_learning.py", "runtime/scoped_learning.py",
        ]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(json.dumps({
        arm: {"exact": outcomes[arm]["exact"], "items": outcomes[arm]["items"],
              "content_correct": outcomes[arm]["content_correct"],
              "lost_anchors": outcomes[arm]["anchors_content_correct_then_lost"],
              "initially_correct_anchors": outcomes[arm]["anchors_content_correct_at_start"],
              "steps": resources[arm]["training_steps"]} for arm in arms
    }))


if __name__ == "__main__":
    main()
