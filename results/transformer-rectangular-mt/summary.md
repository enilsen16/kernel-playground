# Multithreaded rectangular AMX comparison

Packing is performed once before timing. AMX output rows are split across 1, 2, and 4 pthread workers. GPU and Accelerate use the same input matrices.

| Shape | Accelerate | GPU | AMX 1T | AMX 2T | AMX 4T |
|---|---:|---:|---:|---:|---:|
| 1024×4096×1024 | 1.43 | 1.32 | 0.78 | 1.13 | 1.17 |
| 4096×4096×4096 | 1.80 | 4.83 | 0.74 | 1.31 | 1.07 |
| 4096×11008×4096 | 1.76 | 5.55 | 0.46 | 0.64 | 0.71 |
| 11008×4096×4096 | 1.74 | 5.50 | 0.49 | 0.75 | 0.84 |

Values are TFLOP/s from one timed call. All AMX outputs matched the Accelerate reference. Multithreading improves AMX substantially over the single-thread rectangular result for some shapes, but the 4-thread result is not consistently better than 2 threads. GPU remains clearly faster for the large MLP projections.

The harness now keeps packed operands outside the timed AMX region. Repeated long-window timing and energy sampling are still needed before treating these single-call numbers as dispatch thresholds.
