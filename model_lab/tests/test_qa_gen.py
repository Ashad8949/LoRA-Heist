import json
import re
import unittest
from model_lab.qa_gen import generate_qa_records, parse_pairs
from model_lab.data import validate_qa


def passages(n, words=80, book_id="book02"):
    return [{"passage_id": f"{book_id}-p{i:05d}", "book_id": book_id, "source_ref": "x",
             "text": " ".join(f"tok{i}_{j}" for j in range(words))} for i in range(1, n + 1)]


def varied_stub(k=3):
    def stub(prompt):
        pid = re.search(r"tok(\d+)_", prompt).group(1)
        return json.dumps([{"question": f"What is fact {pid} point {j}?", "answer": f"ans{pid}_{j}"} for j in range(k)])
    return stub


class ParseTests(unittest.TestCase):
    def test_extracts_embedded_array(self):
        self.assertEqual(len(parse_pairs('junk [{"question":"What is x?","answer":"y"}] tail')), 1)

    def test_rejects_non_question_and_empty_answer(self):
        raw = json.dumps([{"question": "not a question", "answer": "y"},
                          {"question": "Is this ok?", "answer": ""},
                          {"question": "Is this fine?", "answer": "yes"}])
        pairs = parse_pairs(raw)
        self.assertEqual([p["question"] for p in pairs], ["Is this fine?"])

    def test_malformed_json_is_empty(self):
        self.assertEqual(parse_pairs("no json"), [])
        self.assertEqual(parse_pairs("[not json]"), [])


class GenerateTests(unittest.TestCase):
    def test_records_validate_and_cover_three_splits(self):
        records = generate_qa_records(passages(20), "book02", varied_stub(3))
        self.assertEqual(len(records), 60)
        counts = validate_qa(records, require_reviewed=False)["counts"]
        self.assertEqual(set(counts), {"train", "dev", "test"})

    def test_every_evaluated_fact_is_in_training(self):
        records = generate_qa_records(passages(15), "book02", varied_stub(3))
        train = {r["fact_id"] for r in records if r["split"] == "train"}
        evaluated = {r["fact_id"] for r in records if r["split"] != "train"}
        self.assertTrue(evaluated.issubset(train))

    def test_duplicate_question_wording_is_dropped(self):
        records = generate_qa_records(passages(5), "book02", lambda p: json.dumps(
            [{"question": "Which is identical?", "answer": "a"}]))
        self.assertEqual(len(records), 1)

    def test_requires_usable_pairs(self):
        with self.assertRaisesRegex(ValueError, "usable"):
            generate_qa_records(passages(5), "book02", lambda p: "model refused")

    def test_short_passages_rejected(self):
        with self.assertRaisesRegex(ValueError, "long enough"):
            generate_qa_records(passages(3, words=5), "book02", varied_stub(3))

    def test_provenance_flag_present(self):
        records = generate_qa_records(passages(5), "book02", varied_stub(3))
        self.assertTrue(all(r["auto_generated"] for r in records))
        self.assertTrue(all(r["reviewed"] is False for r in records))
        with self.assertRaisesRegex(ValueError, "reviewed"):
            validate_qa(records)

    def test_shared_seen_wording_prevents_cross_book_duplicates(self):
        shared = set()
        a = generate_qa_records(passages(5), "book02", lambda p: json.dumps(
            [{"question": "Which shared wording is this?", "answer": "a"}]), seen_wording=shared)

        def book01_gen(prompt):
            pid = re.search(r"tok(\d+)_", prompt).group(1)
            return json.dumps([{"question": "Which shared wording is this?", "answer": "dup"},
                               {"question": f"What is unique fact {pid}?", "answer": f"u{pid}"}])

        b = generate_qa_records(passages(4, book_id="book01"), "book01", book01_gen, seen_wording=shared)
        self.assertEqual(len(a), 1)
        self.assertTrue(all("unique fact" in r["question"] for r in b))  # the duplicate was skipped
        wordings = [r["question"].casefold() for r in a + b]
        self.assertEqual(len(wordings), len(set(wordings)))


if __name__ == "__main__":
    unittest.main()
