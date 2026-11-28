from pathlib import Path
import sqlite3
import tempfile
import unittest
import zlib

from runtime.open_qa import LexicalKnowledge, exact_match, token_f1


class OpenQATests(unittest.TestCase):
    def test_answer_alias_normalization_and_partial_f1(self):
        self.assertTrue(exact_match("The New_York!", ["new york"]))
        self.assertFalse(exact_match(None, ["new york"]))
        self.assertAlmostEqual(token_f1("York City", ["New York City"]), .8)

    def test_contentless_retrieval_restores_only_selected_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "knowledge.sqlite3"
            with sqlite3.connect(path) as database:
                database.execute("CREATE TABLE documents (id INTEGER PRIMARY KEY,title TEXT,source TEXT)")
                database.execute("CREATE TABLE passages (id INTEGER PRIMARY KEY,document INTEGER,text BLOB)")
                database.execute("CREATE VIRTUAL TABLE search USING fts5(title,text,content='',tokenize='porter unicode61',detail=none)")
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


if __name__ == "__main__":
    unittest.main()
