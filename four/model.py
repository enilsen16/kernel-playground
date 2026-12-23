"""Generate fixed inputs and a 1x1 convolution equivalent to A @ B."""
import sys
from pathlib import Path

import coremltools as ct
import numpy as np
from coremltools.converters.mil import Builder as mb

out = Path(sys.argv[1])
depth = int(sys.argv[2]) if len(sys.argv) > 2 else 1
batch = int(sys.argv[3]) if len(sys.argv) > 3 else 1
n = int(sys.argv[4]) if len(sys.argv) > 4 else 1024
rng = np.random.default_rng(103)
a, b = rng.choice([-1, 1], (2, n, n)).astype(np.float32)
# Integer sums in [-1024,1024] are exact even in binary16.
for name, data in [('a', a), ('b', b), ('ref', a @ b)]:
    data.tofile(out / name)


# Keep external I/O fixed. Clipping prevents linear folding and keeps
# intermediates integral, so exact verification still works at every depth.
expected = a @ b
for _ in range(1, depth):
    expected = np.clip(expected, -1, 1) @ b
expected.tofile(out / 'model_ref')


@mb.program(input_specs=[mb.TensorSpec(shape=(1, n, 1, n * batch),
                                       dtype=ct.converters.mil.mil.types.fp16)],
            opset_version=ct.target.macOS13)
def network(x):
    weights = b.T.copy().astype(np.float16)[:, :, None, None]
    for _ in range(1, depth):
        x = mb.clip(x=mb.conv(x=x, weight=weights), alpha=np.float16(-1), beta=np.float16(1))
    return mb.conv(x=x, weight=weights, name='product')


ct.convert(network, minimum_deployment_target=ct.target.macOS13,
           skip_model_load=True).save(str(out / 'product.mlpackage'))
