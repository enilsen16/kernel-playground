# Integrated transformer dispatch on longer sequences

The dispatcher compares measured median latencies for the 4096×11008 projection and selects the fastest backend per sequence length.

| Sequence length | Accelerate | GPU | AMX-2T | Selected |
|---:|---:|---:|---:|---|
| 1 | 5.48 ms | 7.24 ms | **3.31 ms** | AMX |
| 8 | 4.17 ms | 7.45 ms | **3.59 ms** | AMX |
| 16 | 4.27 ms | 8.12 ms | **3.77 ms** | AMX |
| 32 | 4.21 ms | 6.96 ms | **3.56 ms** | AMX |
| 64 | 5.35 ms | 8.76 ms | **4.52 ms** | AMX |
| 128 | **7.94 ms** | 10.97 ms | 8.98 ms | Accelerate |
| 256 | 14.11 ms | **13.43 ms** | 19.01 ms | GPU |
| 512 | 23.79 ms | **18.83 ms** | 32.72 ms | GPU |
| 1024 | 46.94 ms | **24.99 ms** | 70.19 ms | GPU |

The dispatch policy is now three-way: AMX for short decode sequences through roughly 64 tokens, Accelerate around 128, and GPU for longer sequences. These thresholds are specific to this M1 Max and the tested projection shape.
