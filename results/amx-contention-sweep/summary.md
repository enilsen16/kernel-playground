# AMX contention sweep

The sweep ran 0, 1, 2, and 4 NEON CPU workers against 1, 2, and 4 AMX issuer threads. Each configuration ran AMX-only (`mask=2`) and CPU+AMX (`mask=3`) with the standard 400 ms warm-up and eight 250 ms windows. Rates below are medians across the eight windows. DCS traffic is system-wide read plus write traffic.

| NEON workers | AMX workers | AMX only products/s | CPU + AMX products/s |
|---:|---:|---:|---:|
| 0 | 1 | 378 | 427 |
| 0 | 2 | 560 | 1,027 |
| 0 | 4 | 1,131 | 1,167 |
| 1 | 1 | 468 | 591 |
| 1 | 2 | 1,013 | 989 |
| 1 | 4 | 1,150 | 1,036 |
| 2 | 1 | 493 | 500 |
| 2 | 2 | 1,057 | 527 |
| 2 | 4 | 785 | 780 |
| 4 | 1 | 407 | 215 |
| 4 | 2 | 532 | 430 |
| 4 | 4 | 810 | 781 |

The one-thread AMX results are much lower than the four-thread result. Two threads capture most of the useful throughput when there is no competing NEON work. With two or four NEON workers, AMX throughput falls sharply, especially for two AMX threads. Four AMX threads are more resilient than two under contention, but still lose about 33% with four NEON workers compared with the no-NEON case.

The AMX-only traffic ranged from roughly 8 to 19 GB/s across configurations. Throughput did not rise monotonically with traffic, so these runs do not indicate a simple DRAM-bandwidth ceiling. The dominant effect is shared CPU execution and scheduling contention. The counters remain proxies and do not expose AMX busy cycles.

The normal `four/summarize.py` was not used because it expects the original three-round, 16-mask CSV schema. `trials.csv` contains all 192 sweep windows.
