import unittest

from .capacity import SMALL, STAGES, facts
from .recognition import LABELS, prompt, trials


class Recognition(unittest.TestCase):
    def test_order_and_distractors(self):
        rows = facts()
        for n in SMALL + STAGES:
            pairs = list(trials(n, rows))
            self.assertEqual(len(pairs), 2 * min(n, 30))
            pool = {call for _, call in rows[:max(n, 4)]}
            for a, b in zip(pairs[::2], pairs[1::2]):
                self.assertNotEqual(a["target"], b["target"])
                self.assertEqual(a["position"], b["position"])
                self.assertEqual(set(a["options"]), set(b["options"]))
                for item in (a, b):
                    self.assertEqual(len(set(item["options"])), 4)
                    self.assertTrue(pool.issuperset(item["options"]))
                    answer = item["options"][LABELS.index(item["target"])]
                    self.assertEqual(answer, rows[item["position"] - 1][1])

    def test_identical_first_ten(self):
        rows = facts()
        prompts = [[prompt(t) for t in trials(n, rows)][:20] for n in STAGES]
        self.assertEqual(prompts[0], prompts[1])
        self.assertEqual(prompts[1], prompts[2])
