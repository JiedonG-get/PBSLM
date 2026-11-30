from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from models.duplex_lm import DuplexConfig
from models.knowledge_lm import KnowledgeLM
from runtime.knowledge_lm import KnowledgeCache, KnowledgeDecoder, fact_page, read_facts, read_unique_path
from runtime.knowledge_shards import KnowledgeShards
from runtime.mutable_graph import Edit, MutableGraph


class KnowledgeLMTests(unittest.TestCase):
    def test_training_state_keeps_fact_copy_distribution_normalized(self):
        model = KnowledgeLM(DuplexConfig(vocab=24, width=16, depth=1, window=8), 2, pointer=True)
        facts = torch.tensor([[[[2, 3], [4, 0], [8, 9]]], [[[3, 2], [5, 0], [9, 8]]]])
        valid = torch.tensor([[True], [False]])
        compiled = model.compile(facts, valid, torch.ones((2, 1)))
        logits, _ = model(torch.tensor([[1, 2], [1, 3]]), memory=compiled)
        torch.testing.assert_close(logits.exp().sum(-1), torch.ones((2, 2)))
        self.assertTrue(torch.isfinite(logits).all())
        logits.sum().backward()

    def test_extending_volume_preserves_catalog_and_original_range(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            with MutableGraph(path / "catalog.sqlite") as catalog:
                catalog.apply("seed", (Edit(15, 2, 9, "catalog record", True),))
                store = KnowledgeShards(path / "store", catalog=catalog, subject_shift=4)
                store.apply("first", (Edit(5, 2, 7, "first range", True),))
                store.add_volume(path / "next-volume", first_shard=3)
                edited = store.apply("remote", (Edit(49, 2, 17, "second volume", True),))
                rows = read_facts(store, [(5, 2), (15, 2), (49, 2)], max_facts=3)
                self.assertEqual([fact.target for fact in rows.facts], [7, 9, 17])
                self.assertTrue(store.file(3).is_relative_to(path / "next-volume"))
                self.assertTrue(rows.complete)
                focused = read_facts(store, [(5, 2), (15, 2)], focus=(15, 2), scores={(5, 2, 7): .8})
                self.assertEqual([fact.support for fact in focused.facts], [.8, 1.])
                self.assertEqual([fact.attention_prior for fact in focused.facts], [.008, 1.])
                with store.revision_fence(rows.version) as current:
                    self.assertTrue(current)
                self.assertFalse(read_facts(store, [(5, 2), (15, 2), (49, 2)], max_facts=2).complete)
                empty = store.revoke("withdraw", edited)
                with store.revision_fence(rows.version) as current:
                    self.assertFalse(current)
                self.assertTrue(empty.receipt["version"] > edited.receipt["version"])
                self.assertEqual([fact.target for fact in read_facts(store, [(5, 2), (15, 2), (49, 2)]).facts], [7, 9])
                amendment = store.apply("replace catalog fact", (Edit(15, 2, 9, "catalog record", False),
                                                                 Edit(15, 2, 10, "revised record", True)))
                self.assertEqual([fact.target for fact in read_facts(store, [(15, 2)]).facts], [10])
                self.assertFalse(read_facts(store, [(15, 2)], max_targets=1).complete)
                store.revoke("restore catalog fact", amendment)
                self.assertEqual([fact.target for fact in read_facts(store, [(15, 2)]).facts], [9])
                with self.assertRaises(ValueError):
                    store.add_volume(path / "unused", first_shard=3)

    def test_revision_reuses_text_state_and_invalidates_proposed_token(self):
        with TemporaryDirectory() as directory, MutableGraph(Path(directory) / "graph.sqlite") as graph:
            model = KnowledgeLM(DuplexConfig(vocab=24, width=16, depth=1, window=8), 1)
            decoder = KnowledgeDecoder(KnowledgeCache(model, lambda field: [int(field)], entries=2))
            graph.apply("first", (Edit(1, 2, 3, "record", True),))
            decoder.refresh(read_facts(graph, [(1, 2)]))
            decoder.push([4, 5, 6])
            text = decoder.state
            suggestion = decoder.propose()
            graph.apply("second", (Edit(1, 2, 3, "record", False), Edit(1, 2, 7, "record", True)))
            latest = read_facts(graph, [(1, 2)])
            self.assertFalse(decoder.commit(suggestion, current_revision=latest.version))
            decoder.refresh(latest)
            self.assertIs(decoder.state, text)
            self.assertTrue(decoder.commit(decoder.propose(), current_revision=latest.version))
            self.assertEqual(decoder.state.position, text.position + 1)

    def test_large_fact_rows_can_be_read_in_bounded_pages(self):
        with TemporaryDirectory() as directory, MutableGraph(Path(directory) / "graph.sqlite") as graph:
            graph.apply("edges", [Edit(5, 2, target, "record", True) for target in range(30, 41)])
            output = []
            cursor = 0
            while cursor is not None:
                page = fact_page(graph, 5, 2, after=cursor, limit=3, scan_limit=2)
                output.extend(item["edge"][-1] for item in page["facts"])
                cursor = page["next_after"]
            self.assertEqual(output, list(range(30, 41)))

    def test_path_preserves_order_and_refuses_conflicting_targets_across_shards(self):
        with TemporaryDirectory() as directory:
            graph = KnowledgeShards(directory, subject_shift=4)
            graph.apply("first", (Edit(5, 2, 19, "one", True),))
            graph.apply("second", (Edit(19, 3, 25, "two", True),))
            status, snapshot = read_unique_path(graph, 5, (2, 3))
            self.assertEqual(status, "complete")
            self.assertEqual([fact.edge for fact in snapshot.facts], [(5, 2, 19), (19, 3, 25)])
            self.assertEqual([fact.sources for fact in snapshot.facts], [("one",), ("two",)])
            conflict = graph.apply("competing fact", (Edit(19, 3, 26, "other", True),))
            self.assertEqual(read_unique_path(graph, 5, (2, 3))[0], "conflicting_evidence")
            with graph.revision_fence(snapshot.version) as fresh:
                self.assertFalse(fresh)
            graph.revoke("undo", conflict)
            self.assertEqual(read_unique_path(graph, 5, (2, 3), scan_limit=1)[0], "scan_budget_reached")
            self.assertEqual(read_unique_path(graph, 5, (2, 3))[1].facts, snapshot.facts)

    def test_target_blocks_support_a_growing_single_address(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            graph = KnowledgeShards(root / "first-volume", target_block_rows=4)
            graph.add_volume(root / "second-volume", first_shard=1)
            graph.apply("hub", [Edit(4096, 1, number, "fact", True) for number in range(100, 125)])
            graph = KnowledgeShards(root / "first-volume")
            after = fact_page(graph, 4096, 1, after=122)
            self.assertEqual([item["edge"][-1] for item in after["facts"]], [123, 124])
            with graph.snapshot() as view:
                self.assertEqual(view.row(4096, 1), tuple(range(100, 125)))
            revision = graph.apply("update hub", (Edit(4096, 1, 124, "fact", False),))
            self.assertEqual(revision.receipt["target_blocks_rewritten"], 1)
            self.assertEqual([item["edge"][-1] for item in fact_page(graph, 4096, 1, after=122)["facts"]], [123])
