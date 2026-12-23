# Decode-sized rectangular projections

The AMX path now pads logical M to a 32-row panel with zero rows, while Accelerate and GPU operate on the logical M. Each backend was repeated five times. The output rows were checked against Accelerate.

| Logical shape | Accelerate median | GPU median | AMX 1T | AMX 2T | AMX 4T |
|---|---:|---:|---:|---:|---:|
| 1×4096×11008 | 5.50 ms | 6.89 ms | 3.48 ms | 3.45 ms | 3.46 ms |
| 8×4096×11008 | 4.17 ms | 6.20 ms | 3.89 ms | 3.29 ms | 3.29 ms |
| 16×4096×11008 | 4.23 ms | 7.58 ms | 3.90 ms | 3.42 ms | 3.40 ms |
| 32×4096×11008 | 4.20 ms | 6.87 ms | 3.83 ms | 3.27 ms | 3.28 ms |

For these small decode batches, AMX is competitive with GPU and can beat it on latency. Accelerate remains fastest in most cases. AMX benefits from two workers, while four provides little additional gain. Padding means the AMX path does extra work for M=1, so these are latency comparisons rather than useful-FLOP efficiency comparisons.

Energy values were sampled over the combined repeated backend batch and are system-level context, not isolated per-backend energy.
