"""Recreate the trained store's CPU seed-zero random basis without torch."""
import numpy as np


def initial_weights(neurons, dim):
    # MT19937 draws, 24 low bits per uniform. Each block of 16 uses
    # eight radii followed by eight angles for a Box-Muller transform.
    if dim % 16:
        raise ValueError("Expected a multiple of 16 features")
    rng = np.random.RandomState(0)
    result = np.empty((neurons, dim), dtype=np.float32)
    for start in range(0, neurons, 256):
        block = result[start:start + 256].reshape(-1, 16)
        bits = rng.randint(0, 2**32, block.shape, dtype=np.uint32)
        uniform = (bits & 0xffffff).astype(np.float32) * (2.0 ** -24)
        radius = np.sqrt(-2 * np.log(1 - uniform[:, :8]))
        angle = (2 * np.pi) * uniform[:, 8:]
        block[:, :8] = radius * np.cos(angle)
        block[:, 8:] = radius * np.sin(angle)
    return result / dim**0.5
