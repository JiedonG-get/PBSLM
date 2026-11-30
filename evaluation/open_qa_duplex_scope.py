"""Replay scoped corrections and conflicting evidence with a real extractive reader."""

import argparse
import asyncio
import gzip
import json
from pathlib import Path

import torch

from evaluation.coded_duplex_replay import audit
from evaluation.provenance import capture
from models.duplex_lm import file_sha256
from runtime.duplex import DuplexSession, Pulse, Revocation
from runtime.duplex_voice import SpeechRenderer
from runtime.narrative_duplex import GroundedDuplexEngine
from runtime.online_learning import Feedback
from runtime.open_qa import ExtractiveReader, LexicalKnowledge, NativeExtractiveReader, exact_match
from runtime.open_qa_memory import OpenQAMemory, open_evidence_session
from scripts.data.prepare_open_qa_knowledge import KnowledgeWriter
from training.train_duplex_text import write_json


QUESTION = "Who designed the Rivermark Observatory?"
NEIGHBOR = "Who directed the Rivermark Observatory?"
REFERENCE = "The Rivermark Observatory was designed by Amara Bell in 1961."
REVISION = "The Rivermark Observatory was designed by Viola Chen in 1961."
NEIGHBOR_REFERENCE = "The Rivermark Observatory was directed by Darius Lee in 1961."
SOURCE = "simulated-verified-document"


async def replay(ledger, output, executable):
    journal, revisions, pcm = [], {}, asyncio.Queue()
    engine = GroundedDuplexEngine(ledger)

    def acknowledged(event):
        engine.acknowledge_audio(event)
        if event["kind"] == "audio_block_completed":
            pcm.put_nowait(event)

    renderer = SpeechRenderer("en", wav=output / "playback.wav", executable=executable, on_audio=acknowledged)

    def observe(event):
        journal.append(event)
        engine.observe_event(event)
        renderer.observe(event)

    session = DuplexSession(engine, ledger=ledger, on_event=observe, output_ready=renderer.can_accept,
                            output_interval=.08)
    renderer.on_capacity_change = session.wake_output

    def collect(tag):
        answer, metadata = ledger.generate([], question=QUESTION)
        adjacent, _ = ledger.generate([], question=NEIGHBOR)
        revisions[tag] = {"answer": answer, "neighbor": adjacent, "version": ledger.version, **metadata}

    async def during_playback(operation):
        start = await session.submit(Pulse(text=QUESTION))
        async with asyncio.timeout(10.):
            while (await pcm.get())["epoch"] != start["speech_epoch"]:
                pass
        revision = await session.feedback(operation)
        await session.flush()
        async with asyncio.timeout(15.):
            while renderer.busy:
                if renderer.task.done():
                    renderer.task.result()
                await asyncio.sleep(.01)
        return revision

    replacement = Feedback("revision", "source-a", QUESTION, REVISION, SOURCE)
    conflict = Feedback("conflict", "source-b", QUESTION, REFERENCE, SOURCE)
    try:
        collect("baseline")
        replaced = await during_playback(replacement)
        collect("replaced")
        contested = await during_playback(conflict)
        collect("contested")
        restored = await during_playback(Revocation("remove-conflict", conflict.event_id, SOURCE))
        collect("restored")
        revoked = await during_playback(Revocation("remove-revision", replacement.event_id, SOURCE))
        collect("revoked")
    finally:
        try:
            await session.close()
        finally:
            await renderer.close()
    audio = list(renderer.events)
    events = {"replaced": replaced, "contested": contested, "restored": restored, "revoked": revoked}
    for name, event in events.items():
        revisions[name]["action"] = event["action"]
        revisions[name]["completed_spoken_phrases"] = [
            item["phrase"] for item in audio if item["kind"] == "audio_finished" and not item["interrupted"]
            and item["epoch"] == event["speech_epoch"]
        ] if event["action"] == "revise" else []
    with gzip.open(output / "timeline.json.gz", "wt", encoding="utf-8") as stream:
        json.dump({"session": journal, "audio": audio}, stream)
    return revisions, audit(journal, audio)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", required=True, type=float)
    parser.add_argument("--espeak", default="espeak-ng")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    reader = (NativeExtractiveReader(args.reader, args.tokenizer, device=args.device)
              if args.tokenizer else ExtractiveReader(args.reader, device=args.device))
    reader_path = args.reader if args.tokenizer else args.reader / "model.safetensors"
    args.output.mkdir(exist_ok=False, parents=True)
    corpus = args.output / "knowledge.sqlite3"
    writer = KnowledgeWriter(corpus)
    try:
        writer.add(f"Rivermark Observatory\n{REFERENCE} {NEIGHBOR_REFERENCE}", "synthetic-reference")
    finally:
        writer.close()
    knowledge = LexicalKnowledge(corpus)
    adapter = OpenQAMemory(knowledge, reader, file_sha256(reader_path), threshold=args.threshold, scoped=True)
    ledger = open_evidence_session(adapter, args.output / "updates.sqlite3")
    try:
        stages, counts = asyncio.run(replay(ledger, args.output, args.espeak))
    finally:
        ledger.close()
        adapter.close()
        knowledge.close()
    checks = {name: exact_match(stages[name]["answer"], [answer]) for name, answer in (
        ("baseline", "Amara Bell"), ("replaced", "Viola Chen"), ("restored", "Viola Chen"),
        ("revoked", "Amara Bell"),
    )}
    checks["conflict_abstained"] = stages["contested"]["answer"] == "不确定" and stages["contested"]["contested_evidence"]
    checks["adjacent_answer_preserved"] = all(item["neighbor"] == stages["baseline"]["neighbor"] for item in stages.values())
    checks["audible_replacement"] = "Viola Chen" in " ".join(stages["replaced"]["completed_spoken_phrases"])
    checks["audio_fenced"] = counts["stale_block_starts"] == counts["block_starts_before_input_decision"] == 0
    write_json(args.output / "report.json", {
        "phase": "finished", "checks": checks, "stages": stages, "duplex": counts,
        "reader_parameters": reader.parameters, "reader_sha256": file_sha256(reader_path),
        "confidence_threshold": args.threshold, "scope": "synthetic evidence, natural question, software PCM",
        "question": QUESTION, "neighbor_question": NEIGHBOR, "peak_cuda_allocated_bytes":
        torch.cuda.max_memory_allocated() if args.device == "cuda" else 0,
        "hashes": {name: file_sha256(args.output / name)
                   for name in ("playback.wav", "timeline.json.gz", "knowledge.sqlite3", "updates.sqlite3")},
        "provenance": capture(("evaluation/open_qa_duplex_scope.py", "runtime/open_qa_memory.py",
                               "runtime/narrative_duplex.py", "runtime/open_qa.py")),
    })


if __name__ == "__main__":
    main()
