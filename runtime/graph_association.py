"""Execute explicit or inferred associations with current, source-backed witnesses."""

from dataclasses import dataclass
from models.relation_paths import RelationPaths
from runtime.mutable_graph import checked_id


@dataclass(frozen=True)
class PathProgram:
    relations: tuple[int, ...]
    repeat: bool = False

    def __post_init__(self):
        if not self.relations or type(self.repeat) is not bool:
            raise ValueError("a program requires relations and a boolean repeat flag")
        for relation in self.relations:
            checked_id(relation)


@dataclass(frozen=True)
class AssociationExample:
    start: int
    targets: tuple[int, ...]

    def __post_init__(self):
        checked_id(self.start)
        for target in self.targets:
            checked_id(target)


def path_candidates(alphabet, maximum_length):
    relations = tuple(dict.fromkeys(checked_id(value) for value in alphabet))
    if not relations or type(maximum_length) is not int or not 1 <= maximum_length <= 4:
        raise ValueError("the relation alphabet cannot be empty and program length must be one to four")
    if sum(len(relations) ** length for length in range(1, maximum_length + 1)) > 4096:
        raise ValueError("limit the alphabet or supply explicit candidate paths")
    return tuple(PathProgram(path) for path in RelationPaths(relations, maximum_length=maximum_length).candidates)


def with_sources(view, chains):
    return [[{"edge": edge, "sources": view.sources(*edge)} for edge in chain] for chain in chains]


def association(graph, start, programs, *, examples=(), functional_relations=(), max_rows=4096, max_edges=65536):
    """Induce programs from examples and answer only from complete, agreeing paths."""
    with graph.snapshot() as view:
        return association_in_snapshot(view, start, programs, examples=examples, functional_relations=functional_relations,
                                       max_rows=max_rows, max_edges=max_edges)


def association_in_snapshot(view, start, programs, *, examples=(), functional_relations=(), max_rows=4096, max_edges=65536):
    checked_id(start)
    programs = tuple(dict.fromkeys(programs))
    examples = tuple(examples)
    functional = frozenset(checked_id(relation) for relation in functional_relations)
    if not programs or len(programs) > 4096:
        raise ValueError("supply between one and 4096 distinct programs")
    if len(examples) > 64:
        raise ValueError("supply no more than 64 examples")

    def run(subject, program):
        return view.path(subject, program.relations, repeat=program.repeat, max_rows=max_rows, max_edges=max_edges)

    def reply(status, viable, alternatives=(), target=None):
        return {"status": status, "version": view.version, "target": target, "programs": len(viable),
                "alternatives": alternatives}

    viable = list(programs)
    for example in examples:
        expected = sorted(set(example.targets))
        survivors = []
        for program in viable:
            found = run(example.start, program)
            if not found["complete"]:
                return reply("budget_exhausted", viable)
            if found["targets"] == expected:
                survivors.append(program)
        viable = survivors
        if not viable:
            return reply("inconsistent_examples", viable)

    alternatives = []
    conflict = False
    for program in viable:
        found = run(start, program)
        if not found["complete"]:
            return reply("budget_exhausted", viable)
        conflicting = [list(row) for row in found["read_rows"]
                       if row[1] in functional and len(view.row(*row)) > 1]
        conflict |= bool(conflicting) or len(found["targets"]) > 1
        alternatives.append({"relations": program.relations, "repeat": program.repeat,
                             "targets": found["targets"], "proofs": with_sources(view, found["proofs"]),
                             "conflicting_rows": conflicting})
    endpoints = {target for entry in alternatives for target in entry["targets"]}
    if conflict or len(endpoints) > 1:
        return reply("conflict", viable, alternatives)
    if any(not entry["targets"] for entry in alternatives):
        return reply("insufficient_evidence", viable, alternatives)
    return reply("answered", viable, alternatives, endpoints.pop())
