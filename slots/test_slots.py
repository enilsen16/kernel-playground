import importlib.util
import unittest

from . import data, fast, hard, select


class Slots(unittest.TestCase):
    def test_common_prefix(self):
        self.assertEqual(fast._common_prefix([1, 2, 3], [1, 2, 4]), 2)
        self.assertEqual(fast._common_prefix([1], [1, 2]), 1)

    def setUp(self):
        self.count = lambda text: len(text.split())
        self.text = "\n".join([
            "The access code for Kestrel Ridge is 58123.",
            "At 12:30 sensor 42 recorded 17 units in zone A1.",
            "The access code for Copper Finch is 90417.",
            "A routine check logged 23 samples from pump 7.",
            "The weather was clear with wind 9 knots.",
        ])

    def test_recent_drops_old_facts(self):
        slots = select.recent(self.text, 12, self.count)
        self.assertNotIn("58123", slots)
        self.assertIn("weather", slots)

    def test_keyword_finds_fact(self):
        slots = select.keyword(self.text, "What is the access code for Kestrel Ridge?",
                               12, self.count)
        self.assertIn("58123", slots)
        self.assertNotIn("90417", slots)

    def test_salient_keeps_fact_lines(self):
        slots = select.salient(self.text, 20, self.count)
        self.assertIn("58123", slots)
        self.assertIn("90417", slots)

    def test_oracle_and_full(self):
        facts = {"Kestrel Ridge": "58123", "Copper Finch": "90417"}
        slots = select.oracle(self.text, facts, 20, self.count)
        self.assertIn("58123", slots)
        self.assertIn("90417", slots)
        self.assertEqual(select.select(self.text, "q", "full", 10, self.count), self.text)
        with self.assertRaises(ValueError):
            select.select(self.text, "q", "missing", 10, self.count)

    def test_canonicalize_reversed_fact(self):
        self.assertEqual(
            hard.canonicalize("Reference Red Canyon is assigned to Vivid Yard."),
            "The access reference for Vivid Yard is Red Canyon.",
        )
        self.assertEqual(hard.canonicalize("Keep this line."), "Keep this line.")

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "requires numpy")
    def test_hard_log_and_features(self):
        log = hard.make_log(11, 80, self.count, fact_count=3)
        self.assertEqual(len(log["facts"]), 3)
        self.assertEqual(len(log["questions"]), 6)
        self.assertEqual(len(log["fact_positions"]), 3)
        for position in log["fact_positions"]:
            self.assertIn("reference", log["text"].splitlines()[position].lower())
        vector = hard.features("The access reference for Kestrel Ridge is Scarlet Horse.")
        self.assertEqual(vector.shape, (hard.DIM,))
        self.assertAlmostEqual(float((vector * vector).sum()), 1.0, places=5)

    def test_log_has_questions_and_facts(self):
        log = data.make_log(7, 80, self.count, fact_count=3)
        self.assertEqual(len(log["facts"]), 3)
        self.assertEqual(len(log["questions"]), 6)
        for question in log["questions"]:
            self.assertIn(question["gold"], log["facts"].values())
        for code in log["facts"].values():
            self.assertIn(code, log["text"])


if __name__ == "__main__":
    unittest.main()
