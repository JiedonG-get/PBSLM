from pathlib import Path
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from evaluation.open_qa_data import question_texts, questions, reserve_questions, select_development


class OpenQADataTests(unittest.TestCase):
    def test_normalized_duplicate_questions_merge_aliases_once(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "questions.parquet"
            table = pa.table({
                "question": ["Who wrote the book?", " WHO wrote the book! ", "Where is the book?"],
                "answer": [["Ada"], ["Augusta Ada"], ["London"]],
            })
            pq.write_table(table, path)
            self.assertEqual(len(questions(path, "nq_open")), 3)
            rows = questions(path, "nq_open", merge_normalized=True)

            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["aliases"], ["Ada", "Augusta Ada"])
            self.assertEqual(len(question_texts(path)), 3)

    def test_development_and_calibration_respect_global_question_exclusions(self):
        training = [
            {"id": str(index), "question": question, "aliases": ["A"], "split": "test"}
            for index, question in enumerate(("held out?", "development!", "squad item.",
                                               "cal one", "cal two", "cal three", "cal four"))
        ]
        development = select_development(training, ("held out", "squad item"), limit=1)
        self.assertEqual(development[0]["question"], "development!")
        calibration = reserve_questions(
            training, [{"question": "held out?", "id": "external"}], limit=2,
            exclude_questions=("squad item",), development_questions=development,
        )
        excluded = {"held out?", "development!", "squad item."}
        self.assertEqual(len(calibration), 2)
        self.assertTrue(all(row["question"] not in excluded for row in calibration))


if __name__ == "__main__":
    unittest.main()
