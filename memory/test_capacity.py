import unittest

from .capacity import STAGES, SMALL, facts, probes, question, score


class Capacity(unittest.TestCase):
    def test_distinct_pairs(self):
        rows = facts()
        self.assertEqual(rows, facts())
        self.assertEqual(len(rows), 1000)
        self.assertEqual(len({site for site, _ in rows}), 1000)
        self.assertEqual(len({call for _, call in rows}), 1000)
        for site, call in rows:
            self.assertFalse(score(question(site), call))

    def test_positions(self):
        unique = set()
        for n in SMALL + STAGES:
            groups = probes(n)
            self.assertEqual(list(groups["first"]), list(range(min(10, n))))
            indices = [i for group in groups.values() for i in group]
            self.assertEqual(len(set(indices)), len(indices))
            self.assertEqual(max(indices), n - 1)
            unique.update(indices)
        self.assertEqual(len(unique), 50)

    def test_score(self):
        self.assertTrue(score("Call sign is **SCARLET Horse**.", "Scarlet Horse"))
        self.assertFalse(score("Scarlet Horseman", "Scarlet Horse"))
        self.assertFalse(score("Scarlet Snow", "Scarlet Horse"))
        self.assertFalse(score("Horse Scarlet", "Scarlet Horse"))
