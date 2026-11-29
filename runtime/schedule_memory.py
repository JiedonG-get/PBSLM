"""Execute floor comparisons over the current versions of schedule records."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import product
import json
import re

from runtime.online_learning import Feedback


EVENT = (
    re.compile(r"(?P<claim>.+?) (?:is scheduled|will take place|has moved) in room (?P<value>[A-Za-z]+)\.", re.I),
    re.compile(r"Room (?P<value>[A-Za-z]+) (?:will host|is booked for) (?P<claim>.+?)\.", re.I),
)
ROOM = (
    re.compile(r"Room (?P<claim>[A-Za-z]+) is on floor (?P<value>\d+)\.", re.I),
    re.compile(r"Floor (?P<value>\d+) contains room (?P<claim>[A-Za-z]+)\.", re.I),
)
DIFFERENT = re.compile(r"\b(?:different|separate|distinct)\b", re.I)
SAME = re.compile(r"\b(?:same|one|share|sharing|common|single)\b", re.I)
FLOOR = re.compile(r"\b(?:floors?|levels?|storeys?)\b", re.I)


@dataclass(frozen=True)
class Verdict:
    label: str
    premises: tuple
    event_ids: tuple
    joined: tuple = ()


def compile_facts(records):
    facts = {"event": {}, "room": {}}
    for record in records:
        for kind, patterns in (("event", EVENT), ("room", ROOM)):
            for pattern in patterns:
                if match := pattern.fullmatch(record.answer):
                    claim = match["claim"].casefold()
                    value = match["value"].casefold()
                    facts[kind].setdefault(claim, {}).setdefault(value, []).append(record.event_id)
                    break
    return facts


def compare_floors(facts, question):
    same, different = bool(SAME.search(question)), bool(DIFFERENT.search(question))
    if same == different or not FLOOR.search(question):
        return Verdict("unknown", (), ())
    entities = {name: match.group() for name in facts["event"]
                if (match := re.search(rf"(?<!\w){re.escape(name)}(?!\w)", question, re.I))}
    if len(entities) != 2:
        return Verdict("unknown", (), ())
    left, right = entities
    left_rooms, right_rooms = facts["event"][left], facts["event"][right]
    floors = facts["room"]
    sources = {event_id for rooms in (left_rooms, right_rooms) for ids in rooms.values() for event_id in ids}
    assignments = ((left, left_rooms), (right, right_rooms))
    premises = tuple(f"{entities[event]} uses room {room.title()}." for event, rooms in assignments
                     for room in sorted(rooms))
    assigned_rooms = sorted(left_rooms.keys() | right_rooms.keys())
    premises += tuple(f"Room {room.title()} is on floor {floor}." for room in assigned_rooms for floor in sorted(floors.get(room, {})))
    joined = tuple(f"{entities[event]} is on floor {floor}."
                   for event, rooms in assignments for floor in sorted({floor for room in rooms for floor in floors.get(room, {})}))
    for room in assigned_rooms:
        sources.update(event_id for ids in floors.get(room, {}).values() for event_id in ids)
    truth = set()
    incomplete = False
    for first, second in product(left_rooms, right_rooms):
        if first not in floors or second not in floors:
            incomplete = True
            continue
        if first == second:
            truth.add(same)
        else:
            for a, b in product(floors[first], floors[second]):
                truth.add((a == b) == same)
    if len(truth) == 2:
        answer = "conflict"
    elif incomplete or not truth:
        answer = "unknown"
    else:
        answer = "yes" if truth.pop() else "no"
    return Verdict(answer, premises, tuple(sorted(sources)), joined)


class ScheduleMemory:
    """Store active source records using the shared online-learning journal."""

    fingerprint = sha256(b"pbslm.schedule_memory.v1").hexdigest()

    def __init__(self):
        self.fit(())

    def fit(self, records):
        self.records = tuple(records)
        self.facts = compile_facts(self.records)
        return {"steps": 0, "active_documents": len(self.records)}

    def checkpoint(self):
        return json.dumps([asdict(record) for record in self.records], ensure_ascii=False).encode()

    def restore(self, payload):
        self.fit(Feedback(**record) for record in json.loads(payload))

    def generate_for(self, question, messages, *, max_new_tokens):
        decision = compare_floors(self.facts, question)
        return decision.label, {"evidence": decision.event_ids}
