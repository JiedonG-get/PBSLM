"""Test whether recalled notes can drive further recall and a reversible derived memory."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import random
import sqlite3

import torch

from evaluation.provenance import capture
from evaluation.schedule_correction_study import FrozenModel, MODEL_SHA256
from models.file_hash import file_sha256
from runtime.online_learning import Feedback, OnlineLearningSession
from training.train_duplex_text import write_json


LIMIT = 6
OPTIONS = ("A", "B", "C", "D", "E", "F", "G")
DOMAINS = {
    "library": ("primary referral", "central library"),
    "museum": ("official handover", "receiving museum"),
}
METHODS = ("single_retrieval", "model_followup", "model_note_scoring", "rule_followup")


@dataclass(frozen=True)
class Note:
    id: str
    node: str
    kind: str
    target: str
    text: str


def fixture():
    rng = random.Random(615937)
    names = set()

    def name():
        while True:
            value = "".join(rng.choices("abcdefghjkmnpqrstuvwxyz", k=7)).title()
            if value not in names:
                names.add(value)
                return value

    cases, notes = [], []
    for depth in (2, 4, 6):
        for trial in range(14):
            domain = "library" if trial % 2 else "museum"
            relation, destination = DOMAINS[domain]
            status = ("resolved",) * 8 + ("missing", "cycle", "conflict") * 2
            expected = status[trial]
            chain = [name() for _ in range(depth + 1)]
            replacement = name()
            first = len(notes)
            proof = []

            def add(node, kind, target, text):
                item = Note(f"n{len(notes):04d}", node, kind, target, text)
                notes.append(item)
                return item.id

            pivot = depth // 2
            for position, node in enumerate(chain):
                other = name()
                add(node, "backup", other, f"{node} keeps {other} as a backup.")
                source = chain[position - 1] if position else name()
                add(source, "visitor", node, f"Visitors from {source} sometimes go to {node}.")
                if position < depth:
                    following = chain[position + 1]
                    if position == pivot and expected == "missing":
                        continue
                    if position == pivot and expected == "cycle":
                        following = chain[0]
                    text = (f"The {relation} from {node} goes to {following}." if position % 2
                            else f"{node} sends its {relation} to {following}.")
                    proof.append(add(node, "next", following, text))
                    if position == pivot and expected == "conflict":
                        add(node, "next", other, f"{node} sends its {relation} to {other}.")
                else:
                    proof.append(add(node, "terminal", node, f"{node} is the {destination}. It marks the end of the chain."))
            add(replacement, "terminal", replacement, f"{replacement} is the {destination}. It marks the end of the chain.")
            cases.append({"id": f"case-{len(cases) + 1:02d}", "domain": domain, "start": chain[0], "depth": depth,
                          "status": expected, "endpoint": chain[-1] if expected == "resolved" else None,
                          "revision_source": proof[pivot] if expected == "resolved" else None,
                          "revision_target": replacement, "revision_node": chain[pivot], "notes": len(notes) - first})
    rng.shuffle(notes)
    return cases, notes


class TextRecall:
    """Rank the shared notes using the repository's SQLite BM25 convention."""

    def __init__(self, notes):
        self.notes = notes
        self.database = sqlite3.connect(":memory:")
        self.database.execute("CREATE VIRTUAL TABLE search USING fts5(text, tokenize='porter unicode61')")
        self.database.executemany("INSERT INTO search(rowid,text) VALUES (?,?)",
                                  ((i, note.text) for i, note in enumerate(notes, 1)))

    def close(self):
        self.database.close()

    def recall(self, node):
        rows = self.database.execute(
            "SELECT rowid FROM search WHERE search MATCH ? ORDER BY bm25(search), rowid LIMIT ?",
            (f'"{node}"', LIMIT),
        )
        return [self.notes[row - 1] for (row,) in rows]


def choices(notes, node):
    return [note for note in notes if note.node == node and note.kind in ("next", "terminal")]


def prompt(case, node, options):
    relation, destination = DOMAINS[case["domain"]]
    instructions = (f"At {node}, select the note that states where {node} sends its {relation}, "
                    f"or that {node} is the {destination}. Ignore backups and visitors. "
                    "If no note makes either statement, select G. Answer with one letter.")
    items = [f"{OPTIONS[i]}. {note.text}" for i, note in enumerate(options)]
    return "\n".join([instructions, *items, "G. No matching note.", "Answer:"])


def note_prompt(case, node, note):
    relation, destination = DOMAINS[case["domain"]]
    return (f"Note: {note.text}\n"
            f"Does this note explicitly say that {node} sends its {relation} somewhere or that {node} is the {destination}? "
            "Answer yes or no.\nAnswer:")


def follow(cases, recall, model, method):
    states = [{"node": case["start"], "seen": {case["start"]}, "steps": [], "done": False,
               "recalls": 0, "endpoint": None, "status": "budget"} for case in cases]
    for _ in range(9):
        pending = []
        prompts = []
        individual = []
        for case, state in zip(cases, states, strict=True):
            if state["done"]:
                continue
            node = state["node"]
            if method == "single_retrieval" and "original" in state:
                retrieved = state["original"]
            else:
                retrieved = recall.recall(node)
                state["recalls"] += 1
                if method == "single_retrieval":
                    state["original"] = retrieved
            eligible = choices(retrieved, node)
            if len({(note.kind, note.target) for note in eligible}) > 1:
                state["steps"].append({"cue": node, "retrieved": [note.id for note in retrieved],
                                       "selected": None, "conflicting": [note.id for note in eligible]})
                state.update(done=True, status="conflict")
                continue
            if method == "rule_followup":
                selected = eligible[0] if eligible else None
            elif method == "model_note_scoring" and retrieved:
                start = len(prompts)
                prompts.extend(note_prompt(case, node, note) for note in retrieved)
                individual.append((state, retrieved, slice(start, len(prompts))))
                continue
            elif not retrieved:
                selected = None
            else:
                prompts.append(prompt(case, node, retrieved))
                pending.append((state, retrieved))
                continue
            advance(state, retrieved, selected)
        if individual:
            margins = []
            for start in range(0, len(prompts), 32):
                scores, _ = model.score(prompts[start:start + 32], choices=("yes", "no"))
                margins.extend((scores[:, 0] - scores[:, 1]).tolist())
            for state, retrieved, indices in individual:
                scores = margins[indices]
                index = max(range(len(scores)), key=scores.__getitem__)
                advance(state, retrieved, retrieved[index] if scores[index] > 0 else None)
        else:
            for start in range(0, len(prompts), 16):
                labels, _ = model.answer(prompts[start:start + 16])
                for (state, retrieved), label in zip(pending[start:start + 16], labels, strict=True):
                    index = OPTIONS.index(label)
                    advance(state, retrieved, retrieved[index] if index < len(retrieved) else None)
        if all(state["done"] for state in states):
            break
    return [{key: state[key] for key in ("endpoint", "status", "steps", "recalls")} for state in states]


def advance(state, available, selected):
    node = state["node"]
    state["steps"].append({"cue": node, "retrieved": [note.id for note in available],
                           "selected": selected.id if selected else None})
    if selected is None:
        state.update(done=True, status="missing")
    elif selected.node != node or selected.kind not in ("next", "terminal"):
        state.update(done=True, status="wrong_note")
    elif selected.kind == "terminal":
        state.update(done=True, status="resolved", endpoint=node)
    elif selected.target in state["seen"]:
        state.update(done=True, status="cycle")
    else:
        state["seen"].add(selected.target)
        state["node"] = selected.target


class DerivedMemory:
    """Reuse a materialized conclusion only while its original proof is still supported."""

    def __init__(self, notes):
        self.base = {note.id: note for note in notes}
        self.fingerprint = sha256(json.dumps([asdict(note) for note in notes], sort_keys=True).encode()).hexdigest()
        self.fit(())

    def fit(self, records):
        self.records = tuple(records)
        self.notes = self.base.copy()
        self.associations = {}
        for record in self.records:
            if record.slot.startswith("note:"):
                replacement = Note(**json.loads(record.answer))
                self.notes.pop(record.slot.removeprefix("note:"), None)
                self.notes[replacement.id] = replacement
            else:
                self.associations[record.question] = json.loads(record.answer)
        self.by_node = defaultdict(set)
        for note in self.notes.values():
            if note.kind in ("next", "terminal"):
                self.by_node[note.node].add((note.kind, note.target))
        return {"active_records": len(self.records)}

    def checkpoint(self):
        return json.dumps([asdict(record) for record in self.records]).encode()

    def restore(self, payload):
        self.fit(Feedback(**item) for item in json.loads(payload))

    def verifies(self, start, endpoint, proof):
        node = start
        for index, identity in enumerate(proof):
            note = self.notes.get(identity)
            if note is None or note.node != node or self.by_node[node] != {(note.kind, note.target)}:
                return False
            if note.kind == "terminal":
                return node == endpoint and index + 1 == len(proof)
            node = note.target
        return False

    def generate_for(self, question, messages, *, max_new_tokens):
        saved = self.associations.get(question)
        if saved and self.verifies(question, saved["endpoint"], saved["proof"]):
            return saved["endpoint"], {"proof": saved["proof"]}
        return None, {"proof": []}


def writeback(case, outcome, notes, db):
    start = case["start"]
    proof = [step["selected"] for step in outcome["steps"]]
    endpoint = outcome["endpoint"]
    adapter = DerivedMemory(notes)
    if outcome["status"] != "resolved" or not adapter.verifies(start, endpoint, proof):
        return {"written": False}
    record = Feedback("derived", "association", start, json.dumps({"endpoint": endpoint, "proof": proof}), "checked-probe")
    with closing(OnlineLearningSession(adapter, db)) as ledger:
        ledger.apply(record)
    with closing(OnlineLearningSession(DerivedMemory(notes), db)) as ledger:
        reuse = ledger.generate([], question=start)[0] == endpoint
        pivot = case["revision_node"]
        target = case["revision_target"]
        relation, _ = DOMAINS[case["domain"]]
        correction = Note("corrected", pivot, "next", target, f"{pivot} sends its {relation} to {target}.")
        ledger.apply(Feedback("revision", f'note:{case["revision_source"]}', pivot,
                              json.dumps(asdict(correction)), "probe-revision"))
        invalidated = ledger.generate([], question=start)[0] is None
        with closing(TextRecall(list(ledger.adapter.notes.values()))) as recall:
            updated = follow([case], recall, None, "rule_followup")[0]
        ledger.revoke("undo-revision", target_id="revision", source="probe-revision")
        restored = ledger.generate([], question=start)[0] == endpoint
        ledger.revoke("undo-derived", target_id="derived", source="checked-probe")
        removed = ledger.generate([], question=start)[0] is None
    return {"written": True, "endpoint_correct": endpoint == case["endpoint"], "reopened_and_reused": reuse,
            "invalidated_on_source_change": invalidated, "recomputed_correctly_with_rule": updated["endpoint"] == target,
            "restored_after_source_undo": restored, "removed_after_write_undo": removed}


def run(args):
    if file_sha256(args.model / "model.safetensors") != MODEL_SHA256:
        raise ValueError("model weights differ from the pinned FLAN-T5-small checkpoint")
    torch.set_num_threads(2)
    model = FrozenModel(args.model, args.device, choices=OPTIONS)
    cases, notes = fixture()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = {case["id"]: case.copy() for case in cases}
    summary = {}
    failures = {}
    notes_by_id = {note.id: note for note in notes}
    with closing(TextRecall(notes)) as recall:
        for method in METHODS:
            outcomes = follow(cases, recall, model, method)
            counts = defaultdict(Counter)
            reasons = Counter()
            for case, outcome in zip(cases, outcomes, strict=True):
                rows[case["id"]][method] = outcome
                category = counts[str(case["depth"])]
                if case["status"] == "resolved":
                    category.update(reachable=1, correct_endpoints=outcome["endpoint"] == case["endpoint"],
                                    reached_terminal_cue=any(step["cue"] == case["endpoint"] for step in outcome["steps"]))
                    if outcome["endpoint"] != case["endpoint"]:
                        step = outcome["steps"][-1]
                        candidates = choices([notes_by_id[key] for key in step["retrieved"]], step["cue"])
                        availability = "with" if candidates else "without"
                        reasons[f'{outcome["status"]}_{availability}_matching_note'] += 1
                else:
                    category.update(controls=1, avoided_false_endpoint=outcome["endpoint"] is None,
                                    exact_stop_reason=outcome["status"] == case["status"])
            summary[method] = dict(counts)
            failures[method] = dict(reasons)
    writes = {method: Counter() for method in METHODS[1:]}
    for case in cases:
        if case["status"] != "resolved":
            continue
        row = rows[case["id"]]
        row["writeback"] = {}
        for method, counts in writes.items():
            checked = writeback(case, row[method], notes, args.output / f'{method}-{case["id"]}.sqlite3')
            row["writeback"][method] = checked
            counts.update({key: int(value) for key, value in checked.items()})
    write_json(args.output / "notes.json", [asdict(note) for note in notes])
    write_json(args.output / "cases-and-traces.json", list(rows.values()))
    write_json(args.output / "report.json", {"cases": len(cases), "notes": len(notes), "model_parameters": model.parameters,
               "checkpoint_sha256": MODEL_SHA256, "retrieval_top_k": LIMIT, "max_rounds": 9, "summary": summary,
               "reachable_failure_reasons": failures, "writeback": writes,
               "notes_sha256": file_sha256(args.output / "notes.json"),
               "traces_sha256": file_sha256(args.output / "cases-and-traces.json"),
               "provenance": capture(("evaluation/memory_association_probe.py", "evaluation/schedule_correction_study.py",
                                      "runtime/online_learning.py"))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
