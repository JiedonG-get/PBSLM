from pathlib import Path
import sqlite3
import tempfile
import unittest
import zlib

from runtime.open_qa import LexicalKnowledge, benchmark_normalizer, exact_match, token_f1


class OpenQATests(unittest.TestCase):
    def test_paged_corpus_preserves_utf8_evidence_and_ranking(self):
        from scripts.data.pack_open_qa_passages import convert
        from scripts.data.prepare_open_qa_knowledge import KnowledgeWriter

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "original.sqlite3"
            target = Path(directory) / "paged.sqlite3"
            writer = KnowledgeWriter(source)
            sentences = " ".join(f"québec ville depuis position{index}" for index in range(256))
            writer.add(f"Québec\n{sentences}", "fixture")
            writer.add("Paris\nThe city of Paris hosts museums and exhibitions.", "fixture")
            writer.close()
            report = convert(source, target, page_windows=3, random_reads=8, reserve=0)
            self.assertGreater(report["passages_verified"], report["pages"])
            original = LexicalKnowledge(source)
            paged = LexicalKnowledge(target)
            try:
                for policy in ({}, {"focused": True}):
                    self.assertEqual(original.retrieve("québec ville position33", **policy),
                                     paged.retrieve("québec ville position33", **policy))
                self.assertEqual(original.retrieve("Paris museum"), paged.retrieve("Paris museum"))
            finally:
                original.close()
                paged.close()

    def test_answer_alias_normalization_and_partial_f1(self):
        self.assertTrue(exact_match("The New_York!", ["new york"]))
        self.assertFalse(exact_match(None, ["new york"]))
        self.assertAlmostEqual(token_f1("York City", ["New York City"]), .8)
        self.assertTrue(exact_match("Jean-Luc Picard", ["Jean Luc Picard"], normalize=benchmark_normalizer("trivia_qa")))
        self.assertTrue(exact_match("7,000", ["7000"], normalize=benchmark_normalizer("nq_open")))

    def test_contentless_retrieval_restores_only_selected_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "knowledge.sqlite3"
            with sqlite3.connect(path) as database:
                database.execute("CREATE TABLE documents (id INTEGER PRIMARY KEY,title TEXT,source TEXT)")
                database.execute("CREATE TABLE passages (id INTEGER PRIMARY KEY,document INTEGER,text BLOB)")
                database.execute("CREATE VIRTUAL TABLE search USING fts5(title,text,content='',tokenize='porter unicode61',detail=full)")
                database.execute("INSERT INTO documents VALUES (1,'France','training-wikipedia')")
                text = "Paris is the capital of France."
                database.execute("INSERT INTO passages VALUES (1,1,?)", (zlib.compress(text.encode()),))
                database.execute("INSERT INTO search(rowid,title,text) VALUES (1,'France',?)", (text,))
            knowledge = LexicalKnowledge(path)
            try:
                rows = knowledge.retrieve("What is the capital of France?", 3)
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["text"], text)
                self.assertEqual(knowledge.retrieve("the of is"), [])
            finally:
                knowledge.close()

    def test_term_frequency_rank_beats_an_earlier_distractor(self):
        from scripts.data.prepare_open_qa_knowledge import KnowledgeWriter

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "knowledge.sqlite3"
            writer = KnowledgeWriter(path)
            writer.add("Other topic\nFrance has many cities and mountains with several historical regions.", "test")
            writer.add("France capital\nParis is the capital of France. Paris is the largest city in France.", "test")
            writer.close()
            knowledge = LexicalKnowledge(path)
            try:
                rows = knowledge.retrieve("What is the capital of France?", 2)
                self.assertEqual(rows[0]["title"], "France capital")
                self.assertLess(rows[0]["score"], rows[1]["score"])
                self.assertEqual(knowledge.retrieve("What is the capital of France?", 2, focused=True)[0]["title"], "France capital")
                self.assertEqual(knowledge.retrieve("zqqmissing", 2, focused=True), [])
            finally:
                knowledge.close()

    def test_retrieval_cache_preserves_order_and_rejects_other_corpus(self):
        from evaluation.open_qa_cache import RetrievalCache, RetrievalWorkers
        from scripts.data.prepare_open_qa_knowledge import KnowledgeWriter

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "knowledge.sqlite3"
            cache_path = Path(directory) / "cache.sqlite3"
            writer = KnowledgeWriter(path)
            writer.add("France\nParis is the capital of France. It is also the largest city in France.", "test")
            writer.close()
            knowledge = LexicalKnowledge(path)
            cache = RetrievalCache(cache_path, {"corpus": "a", "limit": 2})
            try:
                before, reused = cache.retrieve(knowledge, "What is the capital of France?", 2)
                self.assertFalse(reused)
                after, reused = cache.retrieve(knowledge, "What is the capital of France?", 2)
                self.assertTrue(reused)
                self.assertTrue(before)
                self.assertEqual(after, before)
                with self.assertRaises(ValueError):
                    RetrievalCache(cache_path, {"corpus": "b", "limit": 2})
                workers = RetrievalWorkers(knowledge, 2)
                try:
                    items = [{"question": "What is the capital of France?"}, {"question": "zqqmissing"}]
                    prefetched = list(workers.batch(items, cache, 2))
                    self.assertEqual([(passages, reused) for passages, _, reused in prefetched], [(before, True), ([], False)])
                finally:
                    workers.close()
            finally:
                cache.close()
                knowledge.close()


if __name__ == "__main__":
    unittest.main()
