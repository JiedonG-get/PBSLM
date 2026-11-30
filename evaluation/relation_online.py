"""Verify online program induction, local exceptions, and revised PCM over a Wikidata graph."""

import argparse
import asyncio
import gzip
import json
from pathlib import Path
import random
import resource

from evaluation.coded_duplex_replay import audit
from evaluation.provenance import capture
from evaluation.relation_abstraction import RELATIONS, load_graph
from models.duplex_lm import file_sha256
from models.graph_codes import GraphCodes
from runtime.duplex import DuplexSession, Pulse, Revocation
from runtime.duplex_voice import SpeechRenderer
from runtime.narrative_duplex import GroundedDuplexEngine
from runtime.online_learning import Feedback, OnlineLearningSession
from runtime.relation_path_memory import RelationPathMemory, relation_slot
from training.train_duplex_text import write_json


def partition(graph, bindings, slots, seed, sample):
    rng = random.Random(seed)
    order = list(range(len(bindings)))
    rng.shuffle(order)
    examples, heldout, unavailable = [], [], {}
    for subject in order:
        # Compute ground truth by joining the two frozen columns directly.
        target = sorted({bindings[country] for location in graph.get((subject, slots["P19"]), ())
                         for country in graph.get((location, slots["P17"]), ())})
        if target:
            destination = examples if len(examples) < 8 else heldout
            if len(destination) < sample:
                destination.append((bindings[subject], target))
        elif len(unavailable) < sample:
            unavailable[bindings[subject]] = []
        if len(heldout) == len(unavailable) == sample:
            break
    if len(examples) != 8 or len(heldout) != sample or len(unavailable) != sample:
        raise ValueError("not enough independent Wikidata subjects for the fixed trial")
    assert not {subject for subject, _ in examples} & {subject for subject, _ in heldout}
    return examples, dict(heldout), unavailable


def observation(event_id, subject, targets, *, exception=False):
    source = "simulated-confirmation" if exception else "wikidata-two-column-join"
    return Feedback(event_id, relation_slot(subject, exception=exception), subject, json.dumps(targets), source)


def snapshot(ledger, expected, unavailable):
    choices = {subject: ledger.generate([], question=subject)[1]["entities"] for subject in expected}
    answers = sum(bool(values) for values in choices.values())
    correct = sum(choices[subject] == values for subject, values in expected.items())
    return {"version": ledger.version, "questions": len(expected), "answered": answers, "correct": correct,
            "errors_among_answers": answers - correct,
            "unavailable_answered": sum(bool(ledger.generate([], question=subject)[1]["entities"])
                                        for subject in unavailable),
            "snapshot_bytes": len(ledger.adapter.checkpoint())}


async def playback(ledger, output, espeak, question, initial, corrected, fitting, expected, unavailable):
    journal, blocks = [], asyncio.Queue()
    engine = GroundedDuplexEngine(ledger)

    def acknowledged(event):
        engine.acknowledge_audio(event)
        if event["kind"] == "audio_block_completed":
            blocks.put_nowait(event)

    renderer = SpeechRenderer("en", wav=output / "playback.wav", executable=espeak, on_audio=acknowledged)

    def observe(event):
        engine.observe_event(event)
        renderer.observe(event)
        journal.append(event)

    session = DuplexSession(engine, ledger=ledger, output_interval=.08,
                            on_event=observe, output_ready=renderer.can_accept)
    renderer.on_capacity_change = session.wake_output

    async def wait_for_playing(epoch):
        while True:
            item = await asyncio.wait_for(blocks.get(), timeout=10.)
            if item["epoch"] == epoch:
                return

    async def drain():
        await session.flush()
        async with asyncio.timeout(15.):
            while renderer.busy:
                if renderer.task.done():
                    renderer.task.result()
                await asyncio.sleep(.01)

    def heard(epoch, value):
        return any(event["kind"] == "heard_phrase" and event["epoch"] == epoch and event["value"] == value
                   for event in engine.trace)

    formation = []
    try:
        baseline = snapshot(ledger, expected, unavailable)
        start = await session.submit(Pulse(text=question))
        await wait_for_playing(start["speech_epoch"])
        for index, event in enumerate(fitting, start=1):
            receipt = await session.feedback(event)
            if index in (1, 2, 4, 8):
                formation.append({"observations": index, **snapshot(ledger, expected, unavailable),
                                  "consistent_programs": receipt["receipt"]["training"]["consistent_programs"]})
        await drain()
        formed_audible = any(heard(event["speech_epoch"], initial) for event in journal
                             if event["kind"] == "feedback_committed" and event.get("action") == "revise")

        start = await session.submit(Pulse(text=question))
        await wait_for_playing(start["speech_epoch"])
        correction = observation("playback-override", question, [corrected], exception=True)
        applied = await session.feedback(correction)
        replay = await session.feedback(correction)
        await drain()
        change_audible = heard(applied["speech_epoch"], corrected)

        start = await session.submit(Pulse(text=question))
        await wait_for_playing(start["speech_epoch"])
        restored = await session.feedback(Revocation("playback-undo", correction.event_id, "simulated-confirmation"))
        await drain()
        restore_audible = heard(restored["speech_epoch"], initial)
    finally:
        try:
            await session.close()
        finally:
            await renderer.close()
    playback_events = list(renderer.events)
    counters = audit(journal, playback_events)
    with gzip.open(output / "timeline.json.gz", "wt", encoding="utf-8") as stream:
        json.dump({"session": journal, "speech": playback_events, "acknowledgements": list(engine.trace)}, stream)
    return baseline, formation, {"recorded_audio_samples": engine.delivered_samples, **counters,
                                 "formation_audible": formed_audible, "correction_audible": change_audible,
                                 "restore_audible": restore_audible, "duplicate_idempotent": replay["receipt"]["replayed"],
                                 "correction_action": applied["action"], "revocation_action": restored["action"],
                                 "question": question, "initial": initial, "exception": corrected}


def run(args):
    graph, bindings, slots = load_graph(args.source)
    examples, expected, unavailable = partition(graph, bindings, slots, args.seed, args.sample)
    if args.packed_knowledge is None:
        adapter = RelationPathMemory(graph, bindings, tuple(slots.values()))
        return execute(args, adapter, bindings, examples, expected, unavailable)
    del graph
    with GraphCodes(args.packed_knowledge, packed_exact=True) as mapped:
        if mapped.manifest["files"]["triples.tsv.gz"]["sha256"] != file_sha256(args.source):
            raise ValueError("packed graph does not match the source used for the trial")
        adapter = RelationPathMemory(mapped, None, tuple(int(relation[1:]) for relation in RELATIONS))
        return execute(args, adapter, bindings, examples, expected, unavailable)


def execute(args, adapter, bindings, examples, expected, unavailable):
    question, targets = next((subject, values) for subject, values in expected.items() if len(values) == 1)
    corrected = next(name for name in bindings if name != targets[0])
    args.output.mkdir(parents=True, exist_ok=False)
    database = args.output / "feedback.sqlite3"
    ledger = OnlineLearningSession(adapter, database, capacity=32)
    fitting = [observation(f"observation-{index}", subject, values)
               for index, (subject, values) in enumerate(examples)]
    try:
        baseline, formation, duplex = asyncio.run(playback(
            ledger, args.output, args.espeak, question, targets[0], corrected, fitting, expected, unavailable
        ))
        rng = random.Random(args.seed + 1)
        changed = {
            subject: [next(name for name in bindings if name not in expected[subject])]
            for subject in rng.sample(list(expected), k=max(1, args.sample // 50))
        }
        revised_truth = {**expected, **changed}
        before = snapshot(ledger, revised_truth, unavailable)
        updates = [observation(f"exception-{index}", subject, values, exception=True)
                   for index, (subject, values) in enumerate(changed.items())]
        for event in updates:
            ledger.apply(event)
        after = snapshot(ledger, revised_truth, unavailable)
        for event in updates:
            ledger.revoke(f"revoke-{event.event_id}", target_id=event.event_id, source="simulated-confirmation")
        rolled_back = snapshot(ledger, expected, unavailable)
        before_reopen = ledger.adapter.checkpoint()
    finally:
        ledger.close()
    reopened = OnlineLearningSession(adapter, database, capacity=32)
    try:
        reopened_snapshot = snapshot(reopened, expected, unavailable)
        same_checkpoint = reopened.adapter.checkpoint() == before_reopen
        for event in fitting:
            reopened.revoke(f"revoke-{event.event_id}", target_id=event.event_id, source="simulated-confirmation")
        without_evidence = snapshot(reopened, expected, unavailable)
        write_json(args.output / "journal.json", reopened.audit())
    finally:
        reopened.close()
    checks = {
        "untrained_and_fully_revoked_abstain": baseline["answered"] == without_evidence["answered"] == 0,
        "all_heldout_recovered": formation[-1]["correct"] == args.sample,
        "unavailable_abstain": all(item["unavailable_answered"] == 0
                                    for item in [baseline, *formation, before, after, rolled_back]),
        "all_simulated_exceptions_corrected": before["errors_among_answers"] == len(changed)
                                             and after["correct"] == args.sample,
        "rollback_and_reopen_preserve_answers": same_checkpoint and rolled_back["correct"] == args.sample
                                                and reopened_snapshot == rolled_back,
        "revision_while_pcm_plays": duplex["input_while_playing"] >= 3 and duplex["formation_audible"]
                                    and duplex["correction_audible"] and duplex["restore_audible"]
                                    and duplex["stale_block_starts"] == duplex["block_starts_before_input_decision"] == 0,
        "duplicate_is_idempotent": duplex["duplicate_idempotent"],
    }
    write_json(args.output / "report.json", {
        "phase": "finished", "checks": checks, "question_target_relation_path": ["P19", "P17"],
        "seed": args.seed, "neural_parameters": 0, "gpu_bytes": 0,
        "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "source_sha256": file_sha256(args.source), "shared_graph_source_bytes": args.source.stat().st_size,
        "graph_membership": "packed_exact" if args.packed_knowledge is not None else "python_adjacency",
        "fitting_examples": examples, "untrained": baseline, "formation": formation,
        "exceptions": {"count": len(changed), "before": before, "after": after, "revoked": rolled_back},
        "reopened": reopened_snapshot, "fully_revoked": without_evidence, "duplex": duplex,
        "audit_database_bytes": database.stat().st_size,
        "artifacts": {name: file_sha256(args.output / name)
                      for name in ("playback.wav", "timeline.json.gz", "journal.json", "feedback.sqlite3")},
        "provenance": capture(("evaluation/relation_online.py", "evaluation/relation_abstraction.py",
                               "runtime/relation_path_memory.py", "runtime/narrative_duplex.py",
                               "runtime/coded_duplex.py", "runtime/online_learning.py", "runtime/duplex_voice.py",
                               "models/relation_paths.py", "models/graph_codes.py", "models/graph_key_pages.py")),
        "scope": "explicit subject IDs, fixed Wikidata graph and software-clock PCM; supplied evidence and simulated exceptions",
    })
    if not all(checks.values()):
        raise RuntimeError(f"online relation trial failed checks: {checks}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--espeak", default="espeak-ng")
    parser.add_argument("--packed-knowledge", type=Path)
    parser.add_argument("--sample", type=int, default=512)
    parser.add_argument("--seed", type=int, default=714323)
    args = parser.parse_args()
    if args.sample < 8:
        parser.error("at least eight held-out subjects are required")
    run(args)


if __name__ == "__main__":
    main()
