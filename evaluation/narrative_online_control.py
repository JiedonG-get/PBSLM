"""Check learned new names, compositional retention, corrections and source revocation."""

import argparse
import json
from pathlib import Path
import random
from time import perf_counter

import torch

from evaluation.provenance import capture
from models.duplex_lm import file_sha256
from models.narrative_reader import load_narrative_reader
from runtime.narrative_memory import NarrativeSession
from training.train_duplex_text import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worlds", type=int, default=64)
    parser.add_argument("--seed", type=int, default=74431)
    args = parser.parse_args()
    if args.worlds < 1:
        parser.error("positive world count is required")
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    reader, _ = load_narrative_reader(args.checkpoint)
    digest = file_sha256(args.checkpoint)
    rng = random.Random(args.seed)
    trails = []
    started = perf_counter()
    for index in range(args.worlds):
        names = ["z" + "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(12)) for _ in range(6)]
        person, item, before, after, other, other_place = names
        path = args.output / f"world-{index}.sqlite3"
        session = NarrativeSession(reader, digest, path)
        events = []
        try:
            for identity, text in (("initial", f"{person} moved to the {before}."),
                                   ("take", f"{person} picked up the {item}."),
                                   ("move", f"{person} travelled to the {after}."),
                                   ("other", f"{other} went back to the {other_place}.")):
                receipt = session.observe(identity, text, "synthetic-online")
                events.append({"text": text, "receipt": receipt})
            inferred, inferred_meta = session.answer(f"Where is the {item}?")
            prior, prior_meta = session.answer(f"Where was the {item} before the {after}?")
            stable, _ = session.answer(f"Where is {other}?")
            replayed = session.observe("move", f"{person} travelled to the {after}.", "synthetic-online")["replayed"]
            session.revoke("undo", "move", "synthetic-online")
            restored, _ = session.answer(f"Where is the {item}?")
            unknown, _ = session.answer("Where is the nonexistententity?")
            version = session.ledger.version
            rejected = False
            try:
                session.observe("invalid", f"Where is the {item}?", "synthetic-online")
            except ValueError:
                rejected = session.ledger.version == version
            snapshot_bytes = len(session.adapter.checkpoint())
        finally:
            session.close()
        reopened = NarrativeSession(reader, digest, path)
        try:
            reopened_value, _ = reopened.answer(f"Where is the {item}?")
            audit = reopened.ledger.audit()
        finally:
            reopened.close()
        row = {"world": index, "names": names, "inferred": inferred, "inferred_evidence": inferred_meta,
               "prior": prior, "prior_evidence": prior_meta, "other": stable,
               "inference_correct": inferred == after, "history_correct": prior == before,
               "other_retained": stable == other_place, "duplicate_replayed": replayed,
               "revocation_correct": restored == before, "unknown_abstained": unknown == "不确定",
               "invalid_update_atomic": rejected, "reopened_correct": reopened_value == before,
               "compiled_snapshot_bytes": snapshot_bytes, "database_bytes": path.stat().st_size,
               "events": events, "audit": audit}
        trails.append(row)
    metrics = ("inference_correct", "history_correct", "other_retained", "duplicate_replayed", "revocation_correct",
               "unknown_abstained", "invalid_update_atomic", "reopened_correct")
    report = {"phase": "finished", "worlds": args.worlds, "counts": {key: sum(row[key] for row in trails) for key in metrics},
              "seconds": perf_counter() - started, "checkpoint_sha256": digest,
              "database_bytes": sum(row["database_bytes"] for row in trails),
              "provenance": capture(("evaluation/narrative_online_control.py", "runtime/narrative_memory.py",
                                      "models/relational_program.py", "models/narrative_reader.py"))}
    with (args.output / "events.jsonl").open("x", encoding="utf-8") as stream:
        for row in trails:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_json(args.output / "report.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
