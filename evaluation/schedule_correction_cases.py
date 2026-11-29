"""Generate fixed synthetic schedule revisions and questions with known outcomes."""

import argparse
import json
from pathlib import Path
import random


STAGES = ("initial", "corrected", "contested", "conflict_revoked", "restored")
DEV = ("Are {a} and {b} on the same floor?", "Are {a} and {b} on different floors?")
HELD_OUT = (
    "Would someone attending {b} and {a} stay on a single level?",
    "Do the rooms for {a} and {b} share a floor?",
    "Is there one storey for both {b} and {a}?",
    "Will {a} and {b} be held at distinct levels?",
    "Are {b} and {a} assigned to rooms on separate storeys?",
    "Do participants in {a} and {b} need to go to different floors?",
)


FOLLOWUPS = (
    ("Is the floor for {b} the same as the floor for {a}?",
     "Could a visitor to {a} and {b} find both events on one level?",
     "Do {a} and {b} now have a floor in common?",
     "Is a single storey enough to visit {b} and {a}?"),
    ("Do the floors for {b} and {a} differ, with the events on separate levels?",
     "Does visiting {a} and {b} require access to distinct storeys?",
     "Are the assigned floors for {b} and {a} different?",
     "Will {a} and {b} take place on separate floors?"),
)


def question(label, a, b, forms, form, values):
    text = forms[form].format(a=a, b=b)
    return {"category": label, "text": text,
            "stage_questions": dict(zip(STAGES, [text] + [
                wording.format(a=a, b=b) for wording in FOLLOWUPS[form >= (3 if forms == HELD_OUT else 1)]
            ], strict=True)),
            "expected": dict(zip(STAGES, values, strict=True))}


def staged_answers(values):
    before, after = values
    return before, after, "conflict", after, before


def build_cases(count, seed, *, holdout):
    rng = random.Random(seed)
    forms = HELD_OUT if holdout else DEV
    cases = []
    for index in range(count):
        location = "site" if holdout else "lab"
        words = ["".join(rng.choices("bcdfghjklmnpqrstvwxyz", k=5)).title() for _ in range(6)]
        events = [f"{stem} {location} {kind}" for stem, kind in zip(
            words, ("review", "training", "briefing", "workshop", "handover", "walkthrough"), strict=True)]
        rooms = ["".join(rng.choices("abcdefghjkmnpqrstuvwxyz", k=6)).title() for _ in range(5)]
        low, high, remote = rng.sample(range(2, 12), 3)
        toggles_to = index % 2 == 0
        original, changed = (high, low) if toggles_to else (low, high)
        reassigned_event = index % 4 < 2
        event_passages = [f"{event} is scheduled in room {room}." if i % 2 == 0 else f"Room {room} will host {event}."
                          for i, (event, room) in enumerate(zip(events, [rooms[i] for i in (0, 1, 2, 3, 3, 4)], strict=True))]
        floor_values = [original, low, changed if reassigned_event else original, remote]
        room_passages = [f"Room {room} is on floor {floor}." if i % 2 == 0 else f"Floor {floor} contains room {room}."
                         for i, (room, floor) in enumerate(zip(rooms[:4], floor_values, strict=True))]
        documents = [{"event_id": f"notice-{i}", "slot": f"source-a:{i}", "question": "What does the current notice say?",
                      "answer": text, "source": f"schedule-desk-{i}"}
                     for i, text in enumerate(event_passages + room_passages)]
        slot = 0 if reassigned_event else len(events)
        correction = (f"Room {rooms[2]} is booked for {events[0]}." if reassigned_event
                      else f"Floor {changed} contains room {rooms[0]}.")
        conflicting = dict(documents[slot], event_id="disputed", slot="source-b", source="independent-desk")
        revision = dict(documents[slot], event_id="revision", answer=correction)
        eq = ["no", "yes"] if toggles_to else ["yes", "no"]
        reverse = list(reversed(eq))
        same_idx = index % 3 if holdout else 0
        diff_idx = 3 + index % 3 if holdout else 1
        probes = [
            question("changes_equality", events[0], events[1], forms, same_idx, staged_answers(eq)),
            question("changes_inequality", events[0], events[1], forms, diff_idx, staged_answers(reverse)),
            question("stable_yes", events[3], events[4], forms, same_idx, ("yes",) * 5),
            question("stable_no", events[1], events[3], forms, same_idx, ("no",) * 5),
            question("stable_despite_conflict", events[0], events[3], forms, diff_idx, ("yes",) * 5),
            question("missing_floor", events[1], events[5], forms, same_idx, ("unknown",) * 5),
        ]
        cases.append({"id": f"{location}-{index:03d}", "kind": "room_assignment" if reassigned_event else "floor",
                      "documents": documents, "revision": revision, "conflicting": conflicting, "questions": probes})
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data = {"development": build_cases(8, 616324, holdout=False), "holdout": build_cases(48, 381597, holdout=True)}
    args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
