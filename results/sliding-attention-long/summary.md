# Long-sequence fused sliding attention

Forward benchmark uses dimension 64, a 512-token causal window, and chunk size 128.

| Length | Dense peak | Fused peak | Reduction | Dense time | Fused time | Error |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 5.8 MB | 1.0 MB | 5.5× | 30.8 ms | 204.4 ms | 3.6e-7 |
| 2,048 | 19.9 MB | 2.1 MB | 9.5× | 25.9 ms | 99.2 ms | 2.7e-7 |
| 4,096 | 73.4 MB | 4.2 MB | 17.5× | 28.5 ms | 98.2 ms | 2.5e-7 |

The fused kernel's first invocation includes Metal compilation overhead, so its timing is not a warmed throughput measurement. Memory savings scale with sequence length as expected because dense attention grows quadratically while the fused kernel stores only Q/K/V and local threadgroup state.

A 2,048-token backward run used 7.3 MB fused peak versus 59.3 MB dense peak, an 8.1× reduction, with maximum gradient error 3.4e-6. It took 19.7 seconds because the reference dQ/dK/dV kernels recompute local scores extensively. The memory result is promising, while backward compute needs substantial optimization before training use.
