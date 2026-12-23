# M1 Max AMX and memory-traffic analysis

The four-engine sweep records completed 1024x1024 products and system-wide DCS read/write bytes. It does not expose AMX busy cycles, so AMX utilization here means completed AMX products per second. DCS traffic is a system-memory proxy and includes other activity.

## Original sweep

Median AMX throughput and DCS traffic across the 24 samples per mask:

| Workers | AMX products/s | DCS traffic |
|---|---:|---:|
| AMX | 1,133 | 2.15 GB/s |
| CPU + AMX | 980 | 6.87 GB/s |
| GPU + AMX | 1,194 | 16.83 GB/s |
| CPU + GPU + AMX | 943 | 19.68 GB/s |
| ANE + AMX | 1,165 | 6.76 GB/s |
| CPU + ANE + AMX | 882 | 11.61 GB/s |
| GPU + ANE + AMX | 1,137 | 22.85 GB/s |
| CPU + GPU + ANE + AMX | 868 | 23.45 GB/s |

Adding CPU work reduces AMX throughput by about 14% in the AMX-only pair and 23% in the all-engine case. Adding GPU or ANE work alone leaves AMX throughput close to its isolated rate. The corresponding traffic increase is large, but AMX throughput does not track it, which does not look like simple DRAM-bandwidth saturation.

## Interpretation

A 1024x1024 FP32 product has 2.15 billion multiply-add operations and approximately 12.6 MB of minimum input/output traffic if inputs and output are moved once. Its ideal arithmetic intensity is therefore about 171 FLOP/byte using multiply-add as two operations. The observed DCS counters are not a per-product transfer measure because inputs are reused and the counters include all engines and the rest of the system.

The strongest signal is shared CPU-resource contention. AMX issues from CPU threads, so NEON workers compete for CPU execution and scheduling resources. GPU and ANE activity increases system traffic and power use, but does not materially reduce AMX completion rate until CPU workers are added.

This benchmark cannot claim a percentage of peak AMX occupancy. A direct utilization result would require a supported AMX cycle or instruction counter, which this setup does not provide. The current data support a throughput and contention conclusion instead.
