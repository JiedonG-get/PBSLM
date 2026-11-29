"""Verify that ambiguous concept feedback stays out of the live duplex ledger."""

import argparse
import asyncio
from contextlib import closing
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation.concept_memory_endurance import FIXTURES
from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json
from runtime.concept_memory import Binding
from runtime.duplex import DuplexSession, Pulse, Revocation
from runtime.mutable_graph_duplex import MutableGraphLedger
from runtime.narrative_duplex import GroundedDuplexEngine
from runtime.online_learning import Feedback


def feedback(id_, **content):
    return Feedback(id_, "concept", "contextual graph observation", json.dumps(content, ensure_ascii=False), "verified")


async def run_case(path, fixture):
    language, word, first, left, second, right, target_word, target_context = fixture
    if language != "en":
        language_hint = "zh"
    else:
        language_hint = "en"
    target = asdict(Binding(target_word, target_context, language))
    subject = asdict(Binding(word, left, language))
    replacement = asdict(Binding("next", "alternate new index path", "en"))
    verified = feedback("first-fact", operation="ingest_concept_fact", subject=subject, target=target, relation=1)
    uncertain = feedback("uncertain", operation="ingest_concept_fact",
                         subject=asdict(Binding(word, left + " " + right, language)), target=replacement, relation=1)
    conflict = feedback("conflict", operation="ingest_concept_fact", subject=subject, target=replacement, relation=1)
    with closing(MutableGraphLedger(path)) as ledger:
        for token, key, aliases, examples in (
            ("a", "first", [(language, word), (language, first)], [(language, left)]),
            ("b", "second", [(language, word), (language, second)], [(language, right)]),
            ("c", "initial", [(language, target_word)], [(language, target_context)]),
            ("d", "alternative", [("en", "next")], [("en", "alternate new index path")]),
        ):
            ledger.apply(feedback(token, operation="register_concept", key=key, aliases=aliases, examples=examples))
        ledger.apply(verified)
        initial_version = ledger.version
        emissions = []
        updates = []

        def output(event):
            if not updates:
                updates.append(session.feedback(uncertain))
                updates.append(session.feedback(conflict))

        session = DuplexSession(GroundedDuplexEngine(ledger), ledger=ledger, language=language_hint,
                                on_output=output, on_event=emissions.append, output_interval=.001)
        try:
            prompt = json.dumps({"binding": subject, "relations": [1]}, ensure_ascii=False)
            initial = await session.submit(Pulse(text=prompt))
            await session.flush(timeout=5)
            deferred, changed = [await future for future in updates]
            assert deferred["receipt"]["deferred"] and deferred["receipt"]["version"] == initial_version
            assert deferred["action"] == "listen" and changed["action"] == "revise"
            assert changed["during_speech"] and changed["receipt"]["version"] == initial_version + 1
            late = [event for event in emissions if event["kind"] == "output_committed"
                    and event["speech_epoch"] == initial["speech_epoch"] and event["at"] > changed["at"]]
            assert not late
            current = ledger.generate([], question=prompt, expected_version=ledger.version)[0]
            assert current == "不确定"
            undo = await session.feedback(Revocation(event_id="restore", target_id="conflict", source="verified"))
            await session.flush(timeout=5)
            value, evidence = ledger.generate([], question=prompt, expected_version=ledger.version)
            assert value == "initial" and evidence["evidence"][0]["sources"] == ("verified",)
        finally:
            await session.close()
    return {"language": language, "deferred": deferred, "conflict_revision": changed, "undo": undo,
            "stale_tokens": len(late), "restored": value, "events": emissions}


async def run(output, repeats):
    traces = []
    for index in range(repeats):
        for fixture in FIXTURES:
            with TemporaryDirectory(dir=output) as work:
                traces.append(await run_case(Path(work) / "graph.sqlite", fixture))
    return traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=8)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    traces = asyncio.run(run(args.output, args.repeats))
    atomic_json(args.output / "traces.json", traces)
    atomic_json(args.output / "report.json", {"phase": "complete", "cases": len(traces), "ambiguous_writes_deferred": len(traces),
                "revision_fences": len(traces), "restored_paths": len(traces),
                "stale_tokens": sum(row["stale_tokens"] for row in traces),
                "provenance": capture(("evaluation/concept_duplex.py", "runtime/mutable_graph_duplex.py",
                                       "runtime/narrative_duplex.py", "runtime/concept_memory.py"))})


if __name__ == "__main__":
    main()
