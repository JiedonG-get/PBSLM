"""Induce discrete relation-composition programs by intersecting example constraints."""

from itertools import product
import json


class RelationPaths:
    def __init__(self, relations, *, maximum_length=3):
        if maximum_length < 1 or maximum_length > 4 or not relations:
            raise ValueError("a finite relation alphabet and one to four composition steps are required")
        self.relations = tuple(relations)
        self.candidates = tuple(path for length in range(1, maximum_length + 1)
                                for path in product(self.relations, repeat=length))
        self.observations = 0

    @staticmethod
    def execute(graph, subject, path):
        current = frozenset((subject,))
        for relation in path:
            current = frozenset(target for node in current for target in graph.get((node, relation), ()))
            if not current:
                break
        return current

    def observe(self, graph, subject, answer):
        target = frozenset(answer)
        self.candidates = tuple(path for path in self.candidates if self.execute(graph, subject, path) == target)
        self.observations += 1

    def answer(self, graph, subject):
        possible = [self.execute(graph, subject, path) for path in self.candidates]
        if not possible or not possible[0] or any(item != possible[0] for item in possible[1:]):
            return None
        return possible[0]

    def checkpoint(self):
        return json.dumps({"format": "pbslm.relation_paths.v1", "relations": self.relations,
                           "observations": self.observations, "programs": self.candidates},
                          separators=(",", ":")).encode()
