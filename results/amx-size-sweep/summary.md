# AMX matrix-size sweep

The parameterized benchmark was built separately for N = 256, 512, 1024, and 2048. Each run used the quick timing protocol and the fixed AMX 16x16 hardware tile with the existing 32x32 software block. Rates below are median AMX completion rates from the recorded AMX-containing windows. They are exploratory because the quick protocol has four windows and mixes masks.

| N | AMX products/s | Approx. FP32 GFLOP/s |
|---:|---:|---:|
| 256 | 70,513 | 2,366 |
| 512 | 9,495 | 2,549 |
| 1024 | 865 | 1,858 |
| 2048 | 67 | 1,158 |

The smaller matrices have higher product throughput, while effective GFLOP/s peaks around 512 and declines at larger sizes. This is consistent with increasing cache and memory-system pressure, though the quick mixed-mask protocol needs a longer dedicated run before treating the values as final.

AMX's architectural accumulator tile is fixed at 16x16. The next tile experiment should compare software blocking around those fixed tiles, such as 16x16, 32x32, and 64x64, rather than attempting to change the hardware tile itself.
