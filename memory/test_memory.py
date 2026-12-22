import importlib.util
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(importlib.util.find_spec("numpy"), "requires NumPy")
class Initialization(unittest.TestCase):
    def test_reference_basis(self):
        from .initial import initial_weights, np
        w = initial_weights(257, 16)
        self.assertEqual(w.dtype, np.float32)
        np.testing.assert_allclose(w[0, [0, 7, 8, 15]] * 4,
                                   [-1.1258398, -2.1152196, .32227492, -.24727765],
                                   atol=5e-7)
        self.assertFalse(np.array_equal(w[0], w[256]))


@unittest.skipUnless(importlib.util.find_spec("mlx_lm"), "requires MLX-LM")
class Store(unittest.TestCase):
    def test_roundtrip(self):
        from .runtime import Memory, mx
        model = Memory.__new__(Memory)
        model.n, model.dim = 4, 2
        store = mx.ones((4, 2)), mx.zeros((2, 4))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.safetensors"
            model.save(path, store)
            for original, restored in zip(store, model.restore(path)):
                self.assertTrue(mx.array_equal(original, restored).item())
            mx.save_safetensors(str(path), {"w1": store[0]})
            with self.assertRaises(ValueError):
                model.restore(path)
        with self.assertRaises(ValueError):
            model.validate(store[::-1])
        with self.assertRaises(ValueError):
            model.validate((store[0] * float("nan"), store[1]))

    def test_empty_document(self):
        from .runtime import Memory
        with self.assertRaises(ValueError):
            Memory.__new__(Memory).write([])

    def test_fixed_reads_validation_allows_free_form_answers(self):
        from .runtime import Memory
        model = Memory.__new__(Memory)
        model.cfg = {"max_reads": 4}
        with self.assertRaises(AttributeError):
            model.ask("question", object(), fixed_reads=1)
        with self.assertRaises(ValueError):
            model.ask("question", object(), fixed_reads=5)

    def test_tensor_metrics(self):
        from .validate import diff, mx
        a = mx.array([3., 4.])
        stats = diff(a * 2, a)
        self.assertAlmostEqual(stats["relative_l2"], 1.)
        self.assertAlmostEqual(stats["cosine"], 1.)
        self.assertAlmostEqual(stats["max_abs"], 4.)
        with self.assertRaises(ValueError):
            diff(a, a[None])
