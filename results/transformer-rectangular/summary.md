# Rectangular transformer-shaped GEMM comparison

Each shape was measured once with the same random ±1 inputs. AMX uses the rectangular packed layout and fixed 16x16 hardware tiles. Accelerate uses `cblas_sgemm`, and GPU uses Metal Performance Shaders.

| M×K×N | Accelerate GFLOP/s | GPU GFLOP/s | AMX GFLOP/s |
|---|---:|---:|---:|
| 1024×4096×1024 | 1,520 | 1,834 | 720 |
| 4096×4096×4096 | 1,804 | 4,561 | 721 |
| 4096×11008×4096 | 1,845 | 5,721 | 646 |
| 11008×4096×4096 | 1,835 | 5,290 | 735 |

All AMX outputs matched the Accelerate reference exactly for these integer-valued inputs. GPU was fastest on every tested transformer-shaped matrix. Accelerate was consistently ahead of the custom AMX path. This gives us a practical dispatch result: the current AMX implementation is not competitive for these large rectangular projections, while GPU is the preferred path on this M1 Max.

These are initial single-run measurements. A follow-up should add repeated long-window timing and energy sampling before using the exact crossover values for dispatch.
