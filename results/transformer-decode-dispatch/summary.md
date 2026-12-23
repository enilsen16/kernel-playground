# Decode dispatch policy

The policy chooses the lowest measured median latency among Accelerate, GPU, and two-thread AMX for the 4096×11008 projection.

| Batch M | Accelerate | GPU | AMX2 | Choice |
|---:|---:|---:|---:|---|
| 1 | 5.47 ms | 6.63 ms | 3.44 ms | AMX2 |
| 8 | 4.12 ms | 6.45 ms | 3.29 ms | AMX2 |
| 16 | 4.17 ms | 6.16 ms | 3.28 ms | AMX2 |
| 32 | 4.31 ms | 8.99 ms | 3.52 ms | AMX2 |
| 64 | 5.35 ms | 8.78 ms | 4.47 ms | AMX2 |
| 128 | 7.96 ms | 11.77 ms | 9.15 ms | Accelerate |

The initial dispatch rule is AMX with two workers through batch 64, then Accelerate at batch 128. GPU does not win on these decode-shaped sizes. This is a measured policy for the current M1 Max and implementation, not a portable hardware rule.
