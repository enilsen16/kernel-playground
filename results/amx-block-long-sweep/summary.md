# Long software-blocking sweep

At N=1024, five repetitions of four 500 ms AMX-only windows were run with the fixed 16x16 AMX microtiles grouped into software blocks.

| Software block | AMX products/s | Approx. FP32 |
|---:|---:|---:|
| 32x32 | 576 | 1.24 TFLOP/s |
| 64x64 | 1,196 | 2.57 TFLOP/s |

Grouping four 16x16 microtiles into 64x64 outer blocks nearly doubled throughput in this implementation. The result is a strong indication that loop ordering and reuse around the fixed AMX tiles matter substantially.
