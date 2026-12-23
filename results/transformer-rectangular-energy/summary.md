# Repeated rectangular AMX/GPU comparison

Each backend path was run five times per shape. AMX was measured with 1, 2, and 4 workers. Packing was outside the timed region. CPU and GPU energy are IOReport deltas over the complete repeated batch containing all backend paths, so they are system-level context rather than isolated per-backend energy.

| Shape | Accelerate s | GPU s | AMX 1T s | AMX 2T s | AMX 4T s | CPU J | GPU J |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1024×4096×1024 | .00568 | .00552 | .01116 | .00674 | .00789 | 2.36 | .097 |
| 4096×4096×4096 | .07733 | .02967 | .16672 | .09864 | .10941 | 31.54 | 3.36 |
| 4096×11008×4096 | .20002 | .06765 | .49659 | .26882 | .28844 | 85.94 | 10.11 |
| 11008×4096×4096 | .20528 | .06697 | .45008 | .26467 | .28276 | 83.77 | 10.24 |

Repeated timing confirms the earlier ranking. GPU is fastest on the large shapes, and two AMX workers are generally the best AMX setting. Energy values are not per-backend because the current harness samples one combined interval. Isolated energy requires separate process runs for each backend.
