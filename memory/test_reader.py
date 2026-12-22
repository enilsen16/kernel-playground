import importlib.util
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from .babilong_report import locations
from .reader_data import PEOPLE, ROOMS, stories


class StoryData(unittest.TestCase):
    def test_split_and_balance(self):
        rows = list(stories())
        self.assertEqual(len({r["text"] for r in rows}), 30)
        for part, count in (("train", 24), ("validation", 6)):
            subset = [r for r in rows if r["split"] == part]
            self.assertEqual(len(subset), count)
            for name in PEOPLE:
                targets = Counter(r["targets"][name] for r in subset)
                self.assertEqual(targets, {room: count // 6 for room in ROOMS})
                for row in subset:
                    moves = locations(row["text"], name)
                    self.assertEqual(len(moves), 2)
                    self.assertNotEqual(*moves)
                    self.assertEqual(moves[-1], row["targets"][name])


@unittest.skipUnless(importlib.util.find_spec("mlx_lm"), "requires MLX")
class ReaderTraining(unittest.TestCase):
    def test_attention(self):
        from .train_reader import attention, mx
        for n in [1, 9]:
            q = mx.random.normal((1, 4, n, 64))
            k = mx.random.normal((1, 2, 30, 64))
            v = mx.random.normal((1, 2, 30, 64))
            mask = None if n == 1 else "causal"
            expected = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125, mask=mask)
            actual = attention(q, k, v, None, 0.125, mask)
            self.assertTrue(mx.allclose(actual, expected, atol=1e-5).item())

    def test_contrastive_loss(self):
        from .train_reader import contrastive_loss, train, mx
        h = mx.array([1.0, 0.0])
        self.assertAlmostEqual(contrastive_loss(h, h, 0.1).item(), 0.693147, places=5)
        self.assertLess(contrastive_loss(h, mx.array([0.0, 1.0]), 0.1).item(), 0.01)
        for bad in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                train(contrastive=True, temperature=bad)
        for bad in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                train(contrastive=True, contrastive_weight=bad)

    def test_reader(self):
        from .train_reader import mx, init, Memory, REVISIONS
        model = Memory.__new__(Memory)
        model.dim = 16
        model.weights = {"reader.query.weight": mx.eye(16), "reader.out.weight": mx.eye(16)}
        model.scale = 0.01
        store = mx.eye(16), mx.eye(16)
        h = mx.ones((1, 16))
        ref = model.read(h, store)
        adapter = init(16)
        self.assertTrue(mx.array_equal(ref, model.read(h, store, adapter)).item())
        adapter["out_b"] = mx.random.normal((8, 16))
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "reader.safetensors")
            mx.save_safetensors(path, adapter, metadata=REVISIONS)
            model.load_reader(path)
            self.assertFalse(mx.array_equal(ref, model.read(h, store)).item())
            self.assertTrue(mx.array_equal(model.read(h, store, adapter), model.read(h, store)).item())
            mx.save_safetensors(path, {"out_b": adapter["out_b"]}, metadata=REVISIONS)
            with self.assertRaises(ValueError):
                model.load_reader(path)
