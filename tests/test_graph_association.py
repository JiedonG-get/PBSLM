from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

from runtime.mutable_graph import Edit, MutableGraph
from runtime.mutable_graph_cli import dispatch


class AssociationTests(unittest.TestCase):
    def test_induced_program_adapts_to_current_sources_and_rejects_conflict(self):
        with TemporaryDirectory() as root, MutableGraph(Path(root) / "graph.sqlite") as graph:
            graph.apply("learn", [Edit(1, 8, 2, "example-edge", True), Edit(2, 9, 3, "example-edge", True)])
            graph.apply("new", [Edit(4, 8, 5, "new-observation", True), Edit(5, 9, 6, "new-report", True)])
            query = {"operation": "associate", "alphabet": [8, 9], "start": 4, "functional_relations": [8, 9],
                     "examples": [{"start": 1, "targets": [3]}]}
            original = dispatch(graph, query)
            self.assertEqual((original["status"], original["programs"], original["target"]), ("answered", 1, 6))
            self.assertEqual(original["alternatives"][0]["proofs"], [[
                {"edge": [4, 8, 5], "sources": ("new-observation",)},
                {"edge": [5, 9, 6], "sources": ("new-report",)},
            ]])
            write = graph.apply("conflicting", [Edit(5, 9, 7, "second-report", True)])
            conflict = dispatch(graph, query)
            self.assertEqual((conflict["status"], conflict["target"], conflict["version"]), ("conflict", None, write["version"]))
            graph.revoke("undo conflict", "conflicting")
            self.assertEqual(dispatch(graph, query)["target"], 6)
            graph.revoke("undo example", "learn")
            self.assertEqual(dispatch(graph, query)["status"], "inconsistent_examples")

    def test_agreement_requires_evidence_from_each_live_program(self):
        with TemporaryDirectory() as root, MutableGraph(Path(root) / "graph.sqlite") as graph:
            graph.apply("one", [Edit(1, 8, 2, "first", True)])
            query = {"operation": "associate", "programs": [{"relations": [8]}, {"relations": [9]}], "start": 1}
            self.assertEqual(dispatch(graph, query)["status"], "insufficient_evidence")
            graph.apply("two", [Edit(1, 9, 2, "second", True), Edit(2, 8, 3, "first", True)])
            self.assertEqual(dispatch(graph, query)["target"], 2)
            repeated = {**query, "programs": [{"relations": [8], "repeat": True}], "max_edges": 1}
            self.assertEqual(dispatch(graph, repeated)["status"], "budget_exhausted")
