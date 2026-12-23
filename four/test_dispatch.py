import unittest
from pathlib import Path

from four.dispatch import build_policy, choose
from four.shape_dispatch import ShapeDispatcher

RESULTS = Path(__file__).resolve().parents[1] / "results"
POLICY = RESULTS / "shape-calibration" / "policy.json"


class DecodeDispatchTests(unittest.TestCase):
    def test_override_updates_state_even_with_high_hysteresis(self):
        for family, k, n in (("qkv", 4096, 4096), ("mlp_up", 4096, 11008),
                             ("mlp_down", 11008, 4096)):
            dispatcher = ShapeDispatcher(POLICY, confidence_pct=1000)
            for m in (512, 1, 2, 8, 16, 32, 64, 1):
                expected = {512: "gpu", 1: "accelerate"}.get(m, "amx2")
                self.assertEqual(dispatcher.choose(family, m, k, n), expected)
                self.assertEqual(dispatcher.current, expected)
            self.assertEqual(dispatcher.amx_workers(1), 0)
            self.assertEqual(dispatcher.amx_workers(2), 2)

    def test_calibrated_choices_resume(self):
        dispatcher = ShapeDispatcher(POLICY)
        dispatcher.choose("mlp_up", 64, 4096, 11008)
        self.assertEqual(dispatcher.choose("mlp_up", 128, 4096, 11008), "accelerate")
        self.assertEqual(dispatcher.choose("mlp_up", 512, 4096, 11008), "gpu")

    def test_sequence_lookup(self):
        policy = build_policy(RESULTS / "transformer-long-dispatch" / "results.csv")
        self.assertEqual(choose(1, policy), "accelerate")
        for m in range(2, 65):
            self.assertEqual(choose(m, policy), "amx2")
        self.assertEqual(choose(128, policy), "accelerate")
        self.assertEqual(choose(256, policy), "gpu")
