from pathlib import Path
from tempfile import TemporaryDirectory
import gzip
import unittest

from runtime.graph_archive import export_archive, restore_archive
from runtime.graph_overlay_codec import decode_page, encode_fixed, encode_page, encode_rows
from runtime.mutable_graph import BASE_SOURCE, MAX_ID, Edit, MutableGraph


class MutableGraphTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "graph.sqlite"

    def test_retract_one_of_two_paths_then_replace_missing_adjacency(self):
        base = {(1, 1): (2, 3), (2, 2): (4,), (3, 2): (4,)}
        with MutableGraph(self.path, base=base, base_identity="diamond", page_shift=4) as graph:
            graph.reason(1, (1, 2), remember=True)
            graph.reason(4, (1, 2), remember=True)
            removed = graph.apply("first path", [Edit(2, 2, 4, BASE_SOURCE, False)])
            self.assertEqual(removed["invalidated_queries"], 1)
            still_supported = graph.reason(1, (1, 2), remember=True)
            self.assertEqual(still_supported["targets"], [4])
            self.assertEqual(still_supported["proofs"], [[[1, 1, 3], [3, 2, 4]]])
            self.assertTrue(graph.reason(4, (1, 2))["cache_hit"])
            graph.apply("second path", [Edit(3, 2, 4, BASE_SOURCE, False)])
            self.assertEqual(graph.reason(1, (1, 2), remember=True)["targets"], [])
        with MutableGraph(self.path, base=base, base_identity="diamond", page_shift=4) as graph:
            self.assertTrue(graph.reason(1, (1, 2))["cache_hit"])
            restored = graph.revoke("undo second path", "second path")
            self.assertEqual(restored["invalidated_queries"], 1)
            self.assertEqual(graph.reason(1, (1, 2))["targets"], [4])

    def test_reverse_undo_removes_only_target_source_version(self):
        edge = (17, 4, 200)
        with MutableGraph(self.path, base={edge[:2]: (edge[2],)}, base_identity="base", page_shift=4) as graph:
            graph.apply("append", [Edit(*edge, "report", True)])
            graph.apply("withdraw base", [Edit(*edge, BASE_SOURCE, False)])
            graph.apply("amend report", [Edit(*edge, "report", False)])
            graph.revoke("withdraw earlier report", "append")
            graph.revoke("undo amendment", "amend report")
            with graph.snapshot() as snapshot:
                self.assertEqual(snapshot.sources(*edge), ())
                self.assertEqual(snapshot.row(*edge[:2]), ())
            graph.revoke("undo base withdrawal", "withdraw base")
            with graph.snapshot() as snapshot:
                self.assertEqual(snapshot.sources(*edge), (BASE_SOURCE,))
                self.assertEqual(snapshot.row(*edge[:2]), (edge[2],))

    def test_source_only_changes_keep_edge_witnesses_current(self):
        edge = (17, 4, 200)
        with MutableGraph(self.path, base={edge[:2]: (edge[2],)}, base_identity="base") as graph:
            graph.reason(edge[0], (edge[1],), remember=True, shared_proofs=True)
            extra = graph.apply("corroborate", [Edit(*edge, "report", True)])
            withdraw = graph.apply("withdraw base", [Edit(*edge, BASE_SOURCE, False)])
            for receipt in (extra, withdraw):
                self.assertEqual(receipt["invalidated_queries"], 0)
                self.assertEqual(receipt["shards_rewritten"], 0)
            still_present = graph.reason(edge[0], (edge[1],), shared_proofs=True)
            self.assertTrue(still_present["cache_hit"])
            self.assertEqual(still_present["version"], withdraw["version"])
            with graph.snapshot() as current:
                self.assertEqual(current.sources(*edge), ("report",))
            self.assertEqual(graph.revoke("withdraw report", "corroborate")["invalidated_queries"], 1)
            self.assertEqual(graph.reason(edge[0], (edge[1],), shared_proofs=True)["targets"], [])

    def test_old_reader_version_survives_concurrent_handle_edit(self):
        with MutableGraph(self.path) as writer, MutableGraph(self.path) as reader:
            first = writer.apply("initial", [Edit(1, 2, 3, "reference", True)])
            with reader.snapshot() as prior:
                writer.apply("correction", [Edit(1, 2, 3, "reference", False)])
                self.assertEqual(prior.row(1, 2), (3,))
                self.assertEqual(prior.version, first["version"])
                with reader.snapshot() as current:
                    self.assertEqual(current.row(1, 2), ())
                    self.assertEqual(current.version, first["version"] + 1)

    def test_exhausted_search_does_not_store_partial_results(self):
        with MutableGraph(self.path) as graph:
            graph.apply("cycle", [Edit(1, 1, 2, "source", True), Edit(2, 1, 1, "source", True)])
            partial = graph.reason(1, (1,), transitive=True, max_edges=1, remember=True)
            self.assertFalse(partial["complete"])
            self.assertFalse(graph.reason(1, (1,), transitive=True, max_edges=1)["cache_hit"])
            self.assertEqual(graph.reason(1, (1,), transitive=True, remember=True)["targets"], [1, 2])

    def test_compressed_and_legacy_event_receipts_remain_replayable(self):
        from runtime.mutable_graph import json_bytes
        from dataclasses import asdict

        edits = [Edit(index, 1, index + 1, "same source", True) for index in range(1, 32)]
        with MutableGraph(self.path) as graph:
            original = graph.apply("bulk", edits)
            packed, = graph.db.execute("SELECT payload FROM graph_events WHERE token='bulk'").fetchone()
            self.assertTrue(packed.startswith(b"\x00"))
            self.assertEqual(graph.apply("bulk", edits), {**original, "replayed": True})
            plain = json_bytes({"edits": [asdict(edit) for edit in edits]})
            graph.db.execute("UPDATE graph_events SET payload=? WHERE token='bulk'", (plain,))
            self.assertEqual(graph.apply("bulk", edits), {**original, "replayed": True})

    def test_shard_formats_restore_tombstones_and_signed_64_bit_ids(self):
        rows = {(1, 1): {2: True}, (1, MAX_ID): {3: False, MAX_ID: True},
                (MAX_ID, 6): {1: False, MAX_ID - 1: True}}
        for encoder in (encode_fixed, encode_rows, encode_page):
            with self.subTest(encoder=encoder.__name__):
                self.assertEqual(decode_page(encoder(rows)), rows)

    def test_logical_archive_restores_ids_sources_and_selective_undo(self):
        archive = self.path.with_name("archive.gz")
        replica = self.path.with_name("restored.sqlite")
        base = {(1, 1): (2,)}
        with MutableGraph(self.path, base=base, base_identity="reference") as graph:
            identity = graph.entity_id("station")
            graph.apply("extension", [Edit(2, 1, identity, "map", True)])
            graph.apply("withdraw", [Edit(1, 1, 2, BASE_SOURCE, False)])
            graph.revoke("undo-withdraw", "withdraw")
            initial = export_archive(graph, archive)
        self.assertEqual(restore_archive(archive, replica, base=base, base_identity="reference"), initial)
        with MutableGraph(replica, base=base, base_identity="reference") as graph:
            self.assertEqual(graph.entity_name(identity), "station")
            self.assertEqual(graph.reason(1, (1, 1))["targets"], [identity])
            graph.revoke("undo-extension", "extension")
            self.assertEqual(graph.reason(1, (1, 1))["targets"], [])
        raw = gzip.decompress(archive.read_bytes()).replace(b'"map"', b'"bad"')
        archive.write_bytes(gzip.compress(raw))
        corrupt = self.path.with_name("corrupt.sqlite")
        with self.assertRaisesRegex(ValueError, "checksum"):
            restore_archive(archive, corrupt, base=base, base_identity="reference")
        self.assertFalse(corrupt.exists())

    def test_targets_only_has_independent_cache_and_revokes_dependencies(self):
        with MutableGraph(self.path) as graph:
            graph.apply("path", [Edit(1, 1, 2, "a", True), Edit(2, 1, 3, "a", True)])
            compact = graph.reason(1, (1,), transitive=True, targets_only=True, remember=True)
            self.assertEqual(compact["targets"], [2, 3])
            self.assertEqual(compact["proofs"], [])
            full = graph.reason(1, (1,), transitive=True, remember=True)
            self.assertFalse(full["cache_hit"])
            self.assertEqual(full["proofs"][-1], [[1, 1, 2], [2, 1, 3]])
            self.assertTrue(graph.reason(1, (1,), transitive=True, targets_only=True)["cache_hit"])
            self.assertEqual(graph.revoke("undo path", "path")["invalidated_queries"], 2)

    def test_shared_proofs_preserve_typed_prefix_and_invalidate_after_edit(self):
        with MutableGraph(self.path) as graph:
            graph.apply("cycle", [Edit(1, 1, 2, "a", True), Edit(2, 2, 1, "a", True)])
            graph.apply("branch", [Edit(1, 3, 3, "a", True), Edit(1, 3, 4, "a", True)])
            packed = graph.reason(1, (1, 2, 3), shared_proofs=True, remember=True)
            self.assertEqual(packed["targets"], [3, 4])
            self.assertEqual(packed["proof_roots"], [2, 3])
            self.assertEqual(packed["proof_nodes"], [[-1, 1, 1, 2], [0, 2, 2, 1], [1, 1, 3, 3], [1, 1, 3, 4]])
        with MutableGraph(self.path) as graph:
            self.assertEqual(graph.reason(1, (1, 2, 3), shared_proofs=True), {**packed, "cache_hit": True})
            self.assertFalse(graph.reason(1, (1, 2, 3))["cache_hit"])
            self.assertEqual(graph.revoke("undo cycle", "cycle")["invalidated_queries"], 1)
            self.assertEqual(graph.reason(1, (1, 2, 3), shared_proofs=True)["proof_roots"], [])

    def test_repeated_paths_distinguish_an_entity_at_each_phase(self):
        with MutableGraph(self.path) as graph:
            graph.apply("first round", [Edit(1, 1, 2, "a", True), Edit(2, 2, 3, "a", True)])
            graph.apply("second round", [Edit(3, 1, 4, "a", True), Edit(4, 2, 2, "a", True)])
            graph.apply("third round", [Edit(2, 1, 5, "a", True), Edit(5, 2, 1, "a", True)])
            fixed = graph.reason(1, (1, 2), remember=True)
            repeated = graph.reason(1, (1, 2), repeat=True, remember=True)
            self.assertEqual(fixed["targets"], [3])
            self.assertEqual(repeated["targets"], [1, 2, 3])
            self.assertEqual(repeated["proofs"][0], [[1, 1, 2], [2, 2, 3], [3, 1, 4], [4, 2, 2],
                                                    [2, 1, 5], [5, 2, 1]])
            self.assertTrue(graph.reason(1, (1, 2), repeat=True)["cache_hit"])
            self.assertEqual(graph.revoke("cut second round", "second round")["invalidated_queries"], 1)
            self.assertTrue(graph.reason(1, (1, 2))["cache_hit"])
            shorter = graph.reason(1, (1, 2), repeat=True, shared_proofs=True)
            self.assertEqual(shorter["targets"], [3])
            self.assertEqual(shorter["proof_nodes"], [[-1, 1, 1, 2], [0, 2, 2, 3]])

    def test_large_row_blocks_preserve_edits_snapshots_and_archive(self):
        base = {(1, 9): (5, 10)}
        options = {"base": base, "base_identity": "hub", "target_block_rows": 4}
        archive = self.path.with_suffix(".gz")
        restored = self.path.with_name("restored-hub.sqlite")
        with MutableGraph(self.path, **options) as graph:
            original_targets = (5, 10, 20, 30, 40, 50, 60, MAX_ID)
            graph.apply("grow", [Edit(1, 9, target, "a", True) for target in original_targets[2:]])
            self.assertEqual(graph.reason(1, (9,), remember=True)["targets"], list(original_targets))
            with graph.snapshot() as prior:
                outcome = graph.apply("replace", [
                    Edit(1, 9, 10, BASE_SOURCE, False), Edit(1, 9, 31, "a", True), Edit(1, 9, 32, "a", True),
                ])
                self.assertEqual(outcome["shards_examined"], 0)
                self.assertEqual(outcome["target_blocks_rewritten"], 2)
                self.assertEqual(outcome["invalidated_queries"], 1)
                self.assertEqual(prior.row(1, 9), original_targets)
            updated = (5, 20, 30, 31, 32, 40, 50, 60, MAX_ID)
            self.assertEqual(graph.reason(1, (9,), remember=True)["targets"], list(updated))
            export_archive(graph, archive)
        restore_archive(archive, restored, base=base, base_identity="hub")
        with MutableGraph(restored, **options) as graph:
            self.assertEqual(graph.reason(1, (9,))["targets"], list(updated))
            graph.revoke("undo replace", "replace")
            self.assertEqual(graph.reason(1, (9,))["targets"], list(original_targets))
            graph.revoke("undo growth", "grow")
            self.assertEqual(graph.reason(1, (9,))["targets"], [5, 10])
            self.assertEqual(graph.db.execute("SELECT COUNT(*) FROM graph_target_pages").fetchone(), (0,))
