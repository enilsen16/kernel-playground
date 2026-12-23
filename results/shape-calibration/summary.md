# Shape-aware backend calibration

The table covers QKV, MLP-up, and MLP-down projections at sequence lengths 1, 32, 128, and 512. Measured winners use the lowest median latency among Accelerate, GPU, and AMX with two workers.

| Family | M | Measured winner | Best latency | Margin to second |
|---|---:|---|---:|---:|
| QKV | 1 | AMX2 | 1.379 ms | 34.2% |
| QKV | 32 | AMX2 | 1.295 ms | 198.4% |
| QKV | 128 | AMX2 | 3.970 ms | 20.6% |
| QKV | 512 | GPU | 10.249 ms | 60.6% |
| MLP up | 1 | AMX2 | 3.311 ms | 58.0% |
| MLP up | 32 | AMX2 | 3.445 ms | 22.7% |
| MLP up | 128 | Accelerate | 7.690 ms | 13.6% |
| MLP up | 512 | GPU | 19.431 ms | 21.8% |
| MLP down | 1 | AMX2 | 3.589 ms | 30.1% |
| MLP down | 32 | AMX2 | 3.866 ms | 135.0% |
| MLP down | 128 | GPU | 9.441 ms | 28.2% |
| MLP down | 512 | GPU | 18.050 ms | 120.7% |

The crossover depends on projection family. A single sequence-length threshold is inadequate. The policy should key on family and shape, with a confidence margin before switching backends.

## Hysteresis

`four/shape_dispatch.py` above M=64 retains the current backend unless the measured candidate is at least 10% faster. This prevents backend thrashing when measurements are close. The threshold is configurable for latency-sensitive or stability-sensitive deployments.

## Decode policy

The Python dispatcher forces Accelerate at M=1 and padded AMX with two requested workers at M=2–64. Both choices update the current backend regardless of the hysteresis threshold. Above 64 rows the calibrated policy resumes. The table and raw calibration files still report measured winners. Accelerate at M=1 is an explicit preference even though padded AMX measured faster on these inputs.
