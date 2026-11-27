"""Compare a single intent prompt with separate request and factual-change checks."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from unicodedata import normalize

from runtime.continual_chat import ROUTE_INSTRUCTION


REQUEST = (
    "Does the incoming message directly ask the assistant for a new answer or task? "
    "A means yes. B means no. An announcement, a quoted question, or an instruction to "
    "disregard an old notice can be informational. A tentative rumor is informational "
    "when it is only reported. Answer with one letter, A or B."
)
REQUEST_YES_NO = (
    "Is the entire incoming message a direct question or request for the assistant? "
    "An announcement, observation, rumor, or quotation of a third party is not a request. "
    "Reply Yes or No only.\n"
    "Input: Please make a shorter summary. Answer: Yes.\n"
    "Input: The dispatcher asked 'Which door is open?' Answer: No.\n"
    "Input: \u4eca\u5929\u4ece\u54ea\u4e2a\u95e8\u8fdb\u573a\uff1f Answer: Yes.\n"
    "Input: \u4e3b\u7ba1\u786e\u8ba4\u6539\u4ece\u540e\u95e8\u8fdb\u5165\u3002 Answer: No."
)
DECIDED_NOTICE = (
    "Does the incoming message assert a definite new decision or a definite cancellation "
    "that is already in effect? A means yes, the statement announces an actual decision or "
    "cancellation. B means a question, request, quotation, unchanged arrangement, forecast, "
    "proposal, rumor, or speculation. An unrelated decision can still be A. "
    "Base this decision on what the text actually asserts. Answer only A or B."
)
CHANGE = (
    "Does the incoming message state that the previous answer to the active question has changed? "
    "A means it explicitly confirms a different value for that exact fact, or cancels it with no replacement. "
    "B means a request, speculation, quoted report, repetition, different entity, or different attribute. "
    "Use the prior answer only to decide whether the same fact changed. Answer with one letter, A or B."
)
EXTRACT = (
    "Read the incoming notice and identify what changed about the answer to the active question. "
    "If it explicitly confirms a different answer, output ONLY the shortest exact text span from the notice "
    "that gives the new answer. If the active fact was canceled without a new confirmed answer, output WITHDRAW. "
    "If the notice is unrelated, tentative, or repeats the current value, output LISTEN. "
    "Keep the extracted value in its original language. Do not include a sentence or translation. "
    "Example: Question: Which dock is open? Previous answer: Pier Two. Incoming: Dispatch confirms "
    "Pier Three; ignore the older notice. Output: Pier Three. "
    "Example: Question: 演出在哪个厅？ Previous answer: 北厅。 Incoming: 负责人确认演出改到南厅，"
    "原通知作废。 Output: 南厅."
)
VERIFY = (
    "Decide whether the proposed change is directly supported by the incoming notice for the exact requested "
    "fact. A means the notice confirms this precise replacement or explicitly cancels the answer without "
    "a new decision. B means a mismatch, uncertain claim, hypothetical, unrelated fact, or repetition. "
    "If the replacement is the same as the previous answer, use B. Output only A or B."
)
ROUTES = ("speak", "revise", "listen")
DEFAULT_FIXTURE = Path(__file__).with_name("fixtures") / "dialogue_routing_dev_v1.json"


def _messages(instruction, details):
    return [
        {"role": "system", "content": instruction},
        {"role": "user", "content": json.dumps(details, ensure_ascii=False)},
    ]


def decision_input(row):
    """Construct the ordinary input visible at this decision."""
    return {
        "active_question": row["question"],
        "previous_answer": row["previous"],
        "incoming": row["input"],
    }


def _claim(text):
    return " ".join(normalize("NFKC", text).strip().casefold().split()).rstrip(".。")


def parse_extraction(raw, incoming, previous):
    """Require source text for replacement claims and reject repeated values."""
    candidate = raw.strip()
    if not candidate or any(char in candidate for char in "\r\n") or len(candidate) > 120:
        return "invalid", None
    if _claim(candidate) == "listen":
        return "listen", None
    if _claim(candidate) == "withdraw":
        return "withdraw", None
    candidate = candidate.rstrip(".。").strip().strip('"“”「」')
    if not candidate or _claim(candidate) == _claim(previous):
        return "invalid", None
    start = incoming.find(candidate)
    while start != -1:
        end = start + len(candidate)
        if not candidate.isascii() or (
            (start == 0 or not incoming[start - 1].isalnum())
            and (end == len(incoming) or not incoming[end].isalnum())
        ):
            return "replace", candidate
        start = incoming.find(candidate, start + 1)
    return "invalid", None


def _binary(model, instruction, details, labels=("A", "B")):
    logits, accounting = model.score_frozen_labels(
        [_messages(instruction, row) for row in details], labels,
    )
    margins = [float(a - b) for a, b in logits]
    return margins, accounting


def load_examples(source):
    fixture = json.loads(source)
    if fixture["format"] != "pbslm.dialogue_routing_development.v1":
        raise ValueError("unsupported development fixture")
    rows = fixture["examples"]
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("development cases must have distinct IDs")
    for row in rows:
        if row["expected_route"] not in ROUTES:
            raise ValueError(f"invalid route for {row['id']}")
        if row["expected_value"] is not None and (
            row["expected_route"] != "revise" or row["expected_value"] not in row["input"]
        ):
            raise ValueError(f"invalid replacement for {row['id']}")
    return fixture, rows


def compare(model, rows):
    details = [decision_input(row) for row in rows]
    incoming = [{"incoming": row["incoming"]} for row in details]
    requests, request_cost = _binary(model, REQUEST, incoming)
    requests_yes_no, yes_no_cost = _binary(model, REQUEST_YES_NO, incoming, ("Yes", "No"))
    notices, notice_cost = _binary(model, DECIDED_NOTICE, incoming)
    changes, change_cost = _binary(model, CHANGE, details)
    evidence, verify_prompts = {}, []
    for index, context in enumerate(details):
        if context["active_question"] is None:
            continue
        raw, metrics = model.generate_frozen(_messages(EXTRACT, context), max_new_tokens=18)
        operation, value = parse_extraction(raw, context["incoming"], context["previous_answer"])
        evidence[index] = {"raw": raw, "operation": operation, "value": value, "generation": metrics}
        if operation in ("replace", "withdraw"):
            verify_prompts.append((index, {**context, "proposed_operation": operation, "proposed_value": value}))
    if verify_prompts:
        margins, verify_cost = _binary(model, VERIFY, [prompt for _, prompt in verify_prompts])
    else:
        margins, verify_cost = [], {"model_calls": 0, "input_tokens": 0, "output_tokens": 0}
    verified = {index: margin for (index, _), margin in zip(verify_prompts, margins, strict=True)}

    outcomes = []
    for index, row in enumerate(rows):
        old_prompt = [
            {"role": "system", "content": ROUTE_INSTRUCTION},
            {"role": "user", "content": (
                f"Active question: {row['question'] or '(none)'}\n"
                f"Recent observations: \nIncoming text: {row['input']}"
            )},
        ]
        legacy, legacy_metrics = model.generate_frozen(old_prompt, max_new_tokens=12)
        old_label = _claim(legacy)
        if old_label == "revise" and row["question"] is None:
            old_label = "listen"
        if old_label not in ROUTES:
            old_label = "interrupt"
        candidate = evidence.get(index, {})
        verified_margin = verified.get(index)
        request = requests[index] > 0
        request_yn = requests_yes_no[index] > 0
        decided_notice = notices[index] > 0
        change = row["question"] is not None and changes[index] > 0
        grounded = verified_margin is not None and verified_margin > 0
        outcomes.append({
            "id": row["id"], "expected_route": row["expected_route"], "expected_value": row["expected_value"],
            "legacy_raw": legacy, "legacy_accounting": legacy_metrics,
            "request_margin": requests[index], "change_margin": changes[index],
            "request_yes_no_margin": requests_yes_no[index], "decided_notice_margin": notices[index],
            "extraction": candidate, "verification_margin": verified_margin,
            "routes": {
                "legacy": old_label,
                "independent_classifiers": "revise" if change else "speak" if request else "listen",
                "verified_extraction": "revise" if grounded else "speak" if request else "listen",
                "all_checks": "revise" if grounded and change else "speak" if request else "listen",
                "verified_with_yes_no": "revise" if grounded else "speak" if request_yn else "listen",
                "notice_and_verified": (
                    "revise" if grounded and decided_notice else "speak" if request_yn else "listen"
                ),
                "notice_and_all_checks": (
                    "revise" if grounded and change and decided_notice else "speak" if request_yn else "listen"
                ),
            },
        })
    return outcomes, {
        "request": request_cost, "request_yes_no": yes_no_cost, "decided_notice": notice_cost,
        "change": change_cost, "verification": verify_cost,
    }


def summarize(outcomes):
    methods = outcomes[0]["routes"]
    summary = {}
    for method in methods:
        count = Counter((r["expected_route"], r["routes"][method]) for r in outcomes)
        candidates = [r for r in outcomes if r["expected_route"] == r["routes"][method] == "revise"]
        summary[method] = {
            "correct": sum(count[route, route] for route in ROUTES),
            "false_corrections": sum(count[route, "revise"] for route in ("speak", "listen")),
            "missed_corrections": sum(value for (ref, actual), value in count.items()
                                      if ref == "revise" and actual != "revise"),
            "by_expected_route": {
                expected: {actual: value for (ref, actual), value in count.items() if ref == expected}
                for expected in ROUTES
            },
            "correct_replacement_or_withdrawal": sum(
                r["extraction"].get("operation") == ("withdraw" if r["expected_value"] is None else "replace")
                and r["extraction"].get("value") == r["expected_value"] for r in candidates
            ),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float16")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")

    from evaluation.local_qwen_adapter import LocalQwenAdapter
    from evaluation.provenance import capture
    from models.qwen_online_adapter import QwenOnlineAdapter

    data = args.fixtures.read_bytes()
    fixture, rows = load_examples(data)
    base = LocalQwenAdapter(args.model_dir, device=args.device, dtype=args.dtype)
    model = QwenOnlineAdapter(base)
    results, accounting = compare(model, rows)
    report = {
        "format": "pbslm.dialogue_routing_development_results.v1",
        "scope": fixture["scope"], "fixture_sha256": hashlib.sha256(data).hexdigest(),
        "checkpoint_files_sha256": base.file_hashes,
        "summary": summarize(results), "results": results, "classifier_accounting": accounting,
        "provenance": capture([
            "evaluation/dialogue_routing_development.py", "evaluation/local_qwen_adapter.py",
            "models/qwen_online_adapter.py", "runtime/continual_chat.py",
        ]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
