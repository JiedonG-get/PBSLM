import json
import unittest

from evaluation.dialogue_contrast_scale import MANIFEST, TRAIN_GROUPS, freeze_corpus, training_indices, validation_priority


class DialogueContrastScaleTests(unittest.TestCase):
    def test_frozen_corpus_matches_manifest_and_splits(self):
        corpus, manifest = freeze_corpus()
        self.assertEqual(json.loads(MANIFEST.read_bytes()), manifest)
        self.assertEqual(manifest["counts"], {"train": 1056, "validation": 352, "generated_test": 352})
        groups = [{row["group"] for row in rows} for rows in corpus.values()]
        for index, current in enumerate(groups):
            self.assertTrue(all(current.isdisjoint(other) for other in groups[:index]))

    def test_train_groups_are_nested_and_language_matched(self):
        rows = freeze_corpus()[0]["train"]
        indices = [set(training_indices(rows, size)) for size in TRAIN_GROUPS]
        self.assertEqual([len(subset) for subset in indices], [size * 22 for size in TRAIN_GROUPS])
        for before, after in zip(indices[:-1], indices[1:], strict=True):
            self.assertLess(before, after)

    def test_validation_priority_never_uses_test_score(self):
        a = {"groups_per_language": 8, "passes_validation_gates": True, "revise_margin": 0.025,
             "validation": {"macro_recall": 0.9, "false_corrections": 3}, "test_score": 0}
        b = {**a, "groups_per_language": 48, "test_score": 1}
        self.assertGreater(validation_priority(a), validation_priority(b))
        b["validation"] = {"macro_recall": 0.9, "false_corrections": 2}
        self.assertGreater(validation_priority(b), validation_priority(a))
