# Long AMX contention sweep

Five repetitions were run for each CPU/AMX worker combination. Each repetition used four 500 ms windows after the normal 400 ms warm-up. Rates below are medians over 20 windows per cell.

| NEON workers | AMX workers | AMX only products/s | CPU + AMX products/s |
|---:|---:|---:|---:|
| 0 | 1 | 514 | 546 |
| 0 | 2 | 1,138 | 1,147 |
| 0 | 4 | 1,211 | 1,163 |
| 1 | 1 | 523 | 537 |
| 1 | 2 | 1,147 | 1,159 |
| 1 | 4 | 1,186 | 1,217 |
| 2 | 1 | 530 | 508 |
| 2 | 2 | 1,150 | 1,122 |
| 2 | 4 | 1,236 | 1,135 |
| 4 | 1 | 531 | 483 |
| 4 | 2 | 1,151 | 963 |
| 4 | 4 | 1,170 | 1,053 |

The longer run removes the extreme short-window anomalies from the first sweep. One AMX thread delivers about 0.5k products/s, while two threads reach about 1.15k. Adding up to two NEON workers has a small effect. Four NEON workers reduce two-thread AMX throughput by about 16% and four-thread throughput by about 10%.

This supports a moderate shared-CPU contention effect rather than a hard memory-bandwidth ceiling. DCS traffic remains a system-wide proxy and does not expose AMX busy cycles.

The standard summarizer rejects this custom schema because it expects the original three-round, 16-mask sweep. The raw file contains 480 measurement windows.
