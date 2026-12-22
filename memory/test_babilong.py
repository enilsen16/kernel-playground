import unittest

from .babilong import split, WINDOW
from .babilong_report import locations, summary


class Babilong(unittest.TestCase):
    def test_eviction_boundaries(self):
        for n in (0, 1, WINDOW, WINDOW + 1, WINDOW + 4097):
            ids = list(range(n))
            prefix, recent = split(ids)
            self.assertEqual(prefix + recent, ids)
            self.assertEqual(len(recent), min(WINDOW, n))

    def test_locations(self):
        text = ("Mary went back to the kitchen. John moved to the office. "
                "Mary travelled to the garden. Mary had a book.")
        self.assertEqual(locations(text, "Mary"), ["kitchen", "garden"])
        self.assertEqual(locations(text, "John"), ["office"])
        self.assertEqual(locations(text, "Sandra"), [])

    def test_paired_scores(self):
        rows = [dict(fwem=dict(score=a, reads=r), no_reads=dict(score=b), gate=0.4)
                for a, b, r in [(1, 0, 5), (1, 1, 0), (0, 1, 4), (0, 0, 3)]]
        self.assertEqual(summary(rows), dict(stories=4, fwem=2, no_reads=2, helped=1,
                                             hurt=1, consulted=3, gate=0.4, reads=3))
