import unittest

from lab.qwen_report import compare


class Comparison(unittest.TestCase):
    def test_paired_changes_and_tolerance(self):
        def row(i, answer, status):
            return dict(id=str(i), task="change", expected="-10", prediction=answer, status=status)

        before = [row(1, "-9", "wrong"), row(2, "-10", "correct"), row(3, "bad", "invalid")]
        after = [row(3, "-8", "wrong"), row(1, "-10", "correct"), row(2, "-11", "wrong")]
        counts = compare(before, after)["overall"]
        self.assertEqual(counts["gained"], 1)
        self.assertEqual(counts["lost"], 1)
        self.assertEqual(counts["base_within_10pct"], 2)
        self.assertEqual(counts["adapter_within_10pct"], 2)
        self.assertEqual(counts["base_invalid"], 1)
        with self.assertRaises(ValueError):
            compare(before, after[:2])


class Calculator(unittest.TestCase):
    def test_bounds_and_rounding(self):
        from lab.formulas import answer
        for bad in ("__import__('os')", "1/0", "1**999", "1//2", "6 or 7", "2*" * 90, "9.5"):
            self.assertEqual(answer(bad, ""), "")
        self.assertEqual(answer("-(3+2)*6/2", ""), "-15")
        self.assertEqual(answer("-2.345", "Round to two decimals"), "-2.35")

    def test_formula_labels(self):
        from lab.dataset import generate, number
        from lab.formulas import target, answer, prompt
        for row in generate(42, 300):
            if row["split"] != "test":
                self.assertEqual(number(answer(target(row), row["prompt"])), number(row["answer"]))
                self.assertNotIn("Reply with just", prompt(row["prompt"]))
