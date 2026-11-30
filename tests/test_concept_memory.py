from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from runtime.concept_memory import (
    Binding, DEFINITION, EXAMPLE, concept_path, ingest_concept_fact, register_concept, resolve_concept,
    withdraw_concept_support,
)
from runtime.graph_archive import export_archive, restore_archive
from runtime.mutable_graph import GraphVersionChanged, Edit, MutableGraph
from runtime.mutable_graph_cli import dispatch


class ConceptMemoryTests(unittest.TestCase):
    def test_definitions_have_independent_versioned_support(self):
        with TemporaryDirectory() as directory, MutableGraph(Path(directory) / "graph.sqlite") as graph:
            description = [("en", "printed marks on a page")]
            identity = register_concept(graph, "register", "printed text", [("en", "print")], source="manual",
                                        examples=description, definitions=description)["concept"]
            with graph.snapshot() as view:
                (definition,) = view.row(identity, DEFINITION)
                (example,) = view.row(identity, EXAMPLE)
                self.assertNotEqual(definition, example)
            withdraw_concept_support(graph, "withdraw definition", identity, definitions=description, source="manual")
            with graph.snapshot() as view:
                self.assertEqual(view.row(identity, DEFINITION), ())
                self.assertEqual(view.row(identity, EXAMPLE), (example,))
            graph.revoke("restore definition", "withdraw definition")
            with graph.snapshot() as view:
                self.assertEqual(view.sources(identity, DEFINITION, definition), ("manual",))

    def test_examples_and_query_require_current_concept_evidence(self):
        with TemporaryDirectory() as directory, MutableGraph(Path(directory) / "graph.sqlite") as graph:
            def register(form, context):
                record = {"text": form, "context": context, "language": "en"}
                receipt = register_concept(graph, form, form, [("en", form)], source="catalog",
                                           examples=[("en", context)])
                return record, receipt["concept"]

            start, _ = register("bank", "finance mortgage credit")
            middle, middle_id = register("branch", "office teller staff")
            finish, finish_id = register("vault", "steel secure storage")
            query, _ = register("office", "records administration desk")
            relay, relay_id = register("room", "workspace chair interior")
            target, target_id = register("safe", "strongbox valuables secure")
            for token, binder, object_ in (("example-first-hop", start, middle), ("query-first-hop", query, relay)):
                self.assertEqual(ingest_concept_fact(graph, token, Binding(**binder), 1, Binding(**object_),
                                                     source="observation")["status"], "committed")
            graph.apply("second-hop", (Edit(middle_id, 2, finish_id, "records", True),
                                      Edit(relay_id, 2, target_id, "records", True)))
            request = {"operation": "concept_associate", "binding": query, "alphabet": [1, 2],
                       "examples": [{"start": start, "targets": [finish]}]}
            answer = dispatch(graph, request)
            self.assertEqual((answer["status"], answer["target"], answer["programs"]), ("answered", target_id, 1))
            self.assertEqual(answer["alternatives"][0]["proofs"][0][-1]["sources"], ("records",))
            graph.revoke("withhold", "example-first-hop")
            changed = dispatch(graph, request)
            self.assertEqual(changed["status"], "inconsistent_examples")
            graph.revoke("remove-alias", "bank")
            self.assertEqual(dispatch(graph, request)["status"], "unresolved_example")

    def test_concept_path_excludes_an_inactive_intermediate_sense(self):
        with TemporaryDirectory() as directory, MutableGraph(Path(directory) / "graph.sqlite") as graph:
            first = register_concept(graph, "first", "lender", [("en", "bank")], source="lexicon",
                                     examples=[("en", "mortgage credit deposit")])["concept"]
            relay = register_concept(graph, "relay", "financial office", [("en", "branch")], source="lexicon")["concept"]
            graph.apply("route", (Edit(first, 1, relay, "report", True), Edit(relay, 2, 99, "report", True)))
            binding = Binding("bank", "mortgage credit deposit", "en")
            self.assertEqual(concept_path(graph, binding, (1, 2))["target"], 99)
            graph.revoke("retire relay", "relay")
            self.assertEqual(concept_path(graph, binding, (1, 2))["status"], "insufficient_evidence")
            self.assertEqual(graph.reason(first, (1, 2))["targets"], [99])
            new = register_concept(graph, "reuse relay", "financial office", [("en", "branch")], source="review")["concept"]
            self.assertEqual(new, relay)
            self.assertEqual(concept_path(graph, binding, (1, 2))["target"], 99)

    def test_shared_alias_keeps_distinct_senses_and_commits_resolved_fact(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with MutableGraph(root / "original.sqlite") as graph:
                finance = register_concept(graph, "finance", "financial institution",
                                           [("en", "bank"), ("en", "lender")], source="glosses",
                                           examples=[("en", "The bank approves a mortgage loan")])["concept"]
                river = register_concept(graph, "river", "river edge", [("en", "bank")], source="glosses",
                                         examples=[("en", "The river bank holds wet soil")])["concept"]
                settlement = register_concept(graph, "settlement", "village", [("en", "village")], source="glosses",
                                              examples=[("en", "A rural village has nearby farm houses")])["concept"]
                self.assertNotEqual(finance, river)
                subject = Binding("BANK", "Approves a mortgage loan today", "EN")
                target = Binding("village", "rural farm houses", "en")
                with graph.snapshot() as view:
                    self.assertEqual(resolve_concept(view, Binding("bank", "river wet soil", "en"))["concept"], river)
                    self.assertEqual(resolve_concept(view, Binding("lender", subject.context, "en"))["concept"], finance)
                    revision = view.version
                refused = ingest_concept_fact(graph, "silent", Binding("bank", "", "en"), 8, target, source="report")
                self.assertEqual((refused["status"], refused["version"]), ("deferred", revision))
                saved = ingest_concept_fact(graph, "new", subject, 8, target, source="report")
                self.assertEqual(saved["receipt"]["version"], revision + 1)
                self.assertEqual(saved["subject"]["witness"]["example"]["sources"], ["glosses"])
                self.assertEqual(saved["subject"]["witness"]["aliases"][0]["sources"], ["glosses"])
                export_archive(graph, root / "archive.gz")
            restore_archive(root / "archive.gz", root / "restored.sqlite")
            with MutableGraph(root / "restored.sqlite") as graph:
                with graph.snapshot() as view:
                    self.assertEqual(view.sources(finance, 8, settlement), ("report",))
                    self.assertEqual(view.row(river, 8), ())
                rolled = graph.revoke("undo", "new")
                replay = ingest_concept_fact(graph, "new", subject, 8, target, source="report")
                self.assertEqual(replay["receipt"], {**saved["receipt"], "replayed": True})
                self.assertGreater(rolled["version"], replay["receipt"]["version"])
                self.assertEqual(graph.reason(finance, (8,))["targets"], [])

    def test_guarded_proposal_cannot_commit_after_context_revision(self):
        with TemporaryDirectory() as directory, MutableGraph(Path(directory) / "graph.sqlite") as graph:
            graph.apply("change", (Edit(1, 1, 2, "source", True),))
            with self.assertRaises(GraphVersionChanged):
                graph.apply("old", (Edit(1, 1, 3, "source", True),), expected_version=0)
            self.assertEqual(graph.reason(1, (1,))["targets"], [2])

    def test_confirmed_choice_is_pinned_and_obeys_alias_withdrawal(self):
        with TemporaryDirectory() as directory, MutableGraph(Path(directory) / "graph.sqlite") as graph:
            financial = register_concept(graph, "finance", "lender", [("en", "bank"), ("en", "lender")], source="lexicon",
                                         examples=[("en", "mortgage credit loan")])["concept"]
            river = register_concept(graph, "river", "shore", [("en", "bank")], source="lexicon")["concept"]
            destination = register_concept(graph, "town", "town", [("en", "town")], source="lexicon")
            request = {"operation": "confirm_concept_fact", "token": "confirmed", "relation": 1, "source": "editor",
                       "subject": {"text": "bank", "context": "", "language": "en"},
                       "target": {"text": "town", "context": "", "language": "en"}}
            ids = {"subject": financial, "target": destination["concept"], "version": destination["version"] - 1}
            self.assertEqual(dispatch(graph, {**request, "confirmation": ids})["status"], "revision_changed")
            ids["version"] += 1
            actual = {**request, "confirmation": ids}
            self.assertEqual(dispatch(graph, actual)["status"], "committed")
            self.assertEqual(graph.reason(river, (1,))["targets"], [])
            binding = Binding("lender", "mortgage credit loan", "en")
            self.assertEqual(concept_path(graph, binding, (1,))["target"], destination["concept"])
            withdraw_concept_support(graph, "remove alias", financial, aliases=[("en", "bank")], source="lexicon")
            self.assertEqual(concept_path(graph, binding, (1,))["status"], "insufficient_evidence")
            self.assertTrue(dispatch(graph, actual)["receipt"]["replayed"])
            graph.revoke("undo withdrawal", "remove alias")
            self.assertEqual(concept_path(graph, binding, (1,))["evidence"][0]["sources"], ("editor",))

    def test_anchor_witness_distinguishes_shared_alias_without_writing(self):
        with TemporaryDirectory() as directory, MutableGraph(Path(directory) / "graph.sqlite") as graph:
            finance = register_concept(graph, "finance", "lender", [("en", "bank")], source="lexicon")["concept"]
            register_concept(graph, "river", "shore", [("en", "bank")], source="lexicon")
            target = register_concept(graph, "target", "credit", [("en", "credit")], source="lexicon",
                                      examples=[("en", "mortgage finance loan")])["concept"]
            created = graph.apply("verified", (Edit(finance, 3, target, "observation", True),))
            request = {"operation": "concept_anchor_candidates", "relations": [3],
                       "binding": {"text": "bank", "context": "", "language": "en"},
                       "anchor": {"text": "credit", "context": "mortgage finance loan", "language": "en"}}
            output = dispatch(graph, request)
            self.assertEqual(output["version"], created["version"])
            self.assertEqual(output["binding"]["status"], "ambiguous")
            self.assertEqual(output["candidates"], [{
                "concept": finance, "matched_features": [], "score": 0.,
                "evidence": [{"edge": [finance, 3, target], "sources": ("observation",)}],
            }])
            graph.revoke("remove witness", "verified")
            self.assertEqual(dispatch(graph, request)["status"], "insufficient_evidence")

    def test_alias_part_of_speech_narrows_candidates_without_changing_identity(self):
        with TemporaryDirectory() as directory, MutableGraph(Path(directory) / "graph.sqlite") as graph:
            identifiers = {}
            for pos in ("noun", "verb"):
                identifiers[pos] = register_concept(graph, pos, f"{pos} sign", [("en", "sign")], source="dictionary",
                                                     examples=[("en", "official signature document")],
                                                     part_of_speech=pos)["concept"]
            with graph.snapshot() as view:
                context = "official signature document"
                self.assertEqual(resolve_concept(view, Binding("sign", context, "en"))["status"], "ambiguous")
                noun = resolve_concept(view, Binding("sign", context, "en", "N"))
                verb = resolve_concept(view, Binding("sign", context, "en", "VERB"))
                self.assertEqual(noun["concept"], identifiers["noun"])
                self.assertEqual(verb["concept"], identifiers["verb"])

    def test_withdrawal_preserves_independent_alias_support_and_can_be_revoked(self):
        with TemporaryDirectory() as directory, MutableGraph(Path(directory) / "graph.sqlite") as graph:
            aliases = [("en", "seal"), ("en", "stamp")]
            example = [("en", "ink paper rubber")]
            identity = register_concept(graph, "first", "printing seal", aliases, source="catalog",
                                        examples=example, part_of_speech="noun")["concept"]
            register_concept(graph, "second", "printing seal", aliases, source="manual",
                             examples=example, part_of_speech="noun")
            request = {"aliases": [aliases[0]], "part_of_speech": "noun"}
            withdraw_concept_support(graph, "first withdrawal", identity, source="catalog", **request)
            binding = Binding("seal", "ink paper rubber", "en", "noun")
            with graph.snapshot() as view:
                self.assertEqual(resolve_concept(view, binding)["concept"], identity)
            withdraw_concept_support(graph, "second withdrawal", identity, source="manual", **request)
            with graph.snapshot() as view:
                self.assertEqual(resolve_concept(view, binding)["status"], "unknown")
                self.assertEqual(resolve_concept(view, Binding("stamp", binding.context, "en", "n"))["concept"], identity)
            graph.revoke("restore", "first withdrawal")
            with graph.snapshot() as view:
                self.assertEqual(resolve_concept(view, binding)["concept"], identity)

    def test_alias_correction_moves_only_the_indicated_source_and_replays(self):
        with TemporaryDirectory() as directory, MutableGraph(Path(directory) / "graph.sqlite") as graph:
            original = register_concept(graph, "original", "place for documents", [("en", "archive")], source="catalog",
                                        examples=[("en", "vault paper records")], part_of_speech="noun")["concept"]
            register_concept(graph, "corroborate", "place for documents", [("en", "archive")], source="review",
                             examples=[("en", "vault paper records")], part_of_speech="noun")
            corrected = register_concept(graph, "corrected", "preserved records", [("en", "collection")], source="catalog",
                                         examples=[("en", "collection vault paper records")], part_of_speech="noun")["concept"]
            command = {"operation": "correct_concept_alias", "token": "rebind", "old": original, "new": corrected,
                       "text": "Archive", "language": "en", "part_of_speech": "N", "source": "catalog"}
            binding = Binding("archive", "vault paper records", "en", "noun")
            move = dispatch(graph, command)
            self.assertEqual(move["version"], 4)
            self.assertEqual(dispatch(graph, command), {**move, "replayed": True})
            with graph.snapshot() as view:
                outcome = resolve_concept(view, binding)
                self.assertEqual(outcome["status"], "ambiguous")
                self.assertEqual({row["concept"] for row in outcome["candidates"]}, {original, corrected})
            graph.revoke("revert", "rebind")
            with graph.snapshot() as view:
                self.assertEqual(resolve_concept(view, binding)["concept"], original)

    def test_concept_path_rechecks_fact_after_its_binding_evidence_changes(self):
        with TemporaryDirectory() as directory, MutableGraph(Path(directory) / "graph.sqlite") as graph:
            original = register_concept(graph, "registered", "financial institution", [("en", "bank"), ("en", "lender")],
                                        source="gloss", examples=[("en", "mortgage loan credit")])["concept"]
            town = register_concept(graph, "target", "town", [("en", "town")], source="gloss",
                                    examples=[("en", "rural families houses")])["concept"]
            query = Binding("lender", "mortgage loan credit", "en")
            intake = ingest_concept_fact(graph, "observed", Binding("bank", query.context, "en"), 1,
                                         Binding("town", "rural families houses", "en"), source="observation")
            self.assertEqual(intake["status"], "committed")
            self.assertEqual(concept_path(graph, query, (1,))["target"], town)
            register_concept(graph, "collision", "bank building", [("en", "bank")],
                             source="new usage", examples=[("en", "mortgage loan credit")])
            result = concept_path(graph, query, (1,))
            self.assertEqual(result["binding"]["concept"], original)
            self.assertEqual(result["status"], "insufficient_evidence")
            graph.apply("corroboration", (Edit(original, 1, town, "confirmed IDs", True),))
            self.assertEqual(concept_path(graph, query, (1,))["evidence"][0]["sources"], ("confirmed IDs",))
            graph.revoke("undo collision", "collision")
            self.assertEqual(concept_path(graph, query, (1,))["evidence"][0]["sources"],
                             ("confirmed IDs", "observation"))
