# Concurrent matrix products on an M1 Max

This tests how many independent 1024 × 1024 dense matrix products the machine can finish per second. It measures throughput across jobs. It does not split one matrix or transformer layer across devices.

Run from the project root on an M1 Max with macOS 15, Xcode Command Line Tools, PyPI access and Python 3.9 (the tested interpreter).

```sh
sh four/run.sh results/new-four
python3 four/summarize.py results/four-m1-max/trials.csv
```

The first command builds in a temporary directory and takes about two minutes plus setup. The second only reanalyzes the included measurements. Metal and Core ML require device access. No root access is required. The AMX instructions and IOReport counters are undocumented and specific to this machine. Other chips or OS releases may give different counter names or an illegal instruction. The results were measured with macOS 15.8.3, Apple clang 17 and 64 GiB of unified memory.

## Workloads

Every worker repeats the same seeded A × B with independent output storage. Weights and inputs are resident. One-time compilation, packing and layout conversions are excluded. Dispatch, completion waits and Core ML prediction overhead are included. Random ±1 inputs make the reference and every partial sum exactly representable at either precision. All 1,048,576 entries of each path are checked against NumPy before timing.

- CPU uses four threads, each computing complete products with FP32 NEON instructions and a 4 × 16 output tile.
- AMX uses two additional CPU threads issuing undocumented FP32 outer products to four 16 × 16 accumulators per tile. See the [instruction description](https://github.com/corsix/amx/blob/main/fma.md). CPU and AMX share hardware resources and a power counter.
- GPU uses Metal Performance Shaders FP32 matrix multiplication. One submission thread waits for each batch of eight products before counting it.
- ANE uses a Core ML FP16 1 × 1 convolution with B embedded as fixed weights. Channels represent the reduction dimension and spatial positions represent rows. Core ML allows CPU fallback, so check the ANE0 energy above idle as evidence of real ANE work. Some CPU work is expected.

### Optimized sweep

Run `sh four/run.sh results/new-optimized optimized` to repeat all 15 combinations and idle with the same trial order and worker counts. This mode uses a single ANE caller with IOSurface-backed input and reusable output. Each call concatenates eight copies of A along the spatial dimension. The benchmark checks all eight output blocks and counts eight products per completed call. The GPU already counts eight products per submission. The original single-product ANE mode remains the default.

See the [optimized samples](../results/four-optimized/trials.csv) and [summary](../results/four-optimized/summary.csv). Compare with the [original sweep](../results/four-m1-max/summary.csv). Cases without ANE use unchanged code paths and give an indication of run-to-run variation.

A product counts as one job regardless of precision. These numbers are specific to the chosen thread counts, input reuse, layouts and batching. They are neither hardware peaks nor predictions of LLM token rates.

## How to read the data

Mask bits 1, 2, 4 and 8 stand for CPU, AMX, GPU and ANE. Each of three rounds changes the order of 16 cases including idle. Each case warms up for 400 ms and then samples eight windows of approximately 250 ms. Time uses actual elapsed seconds. Product counts include only completions, so work crossing a boundary adds some noise. Positive counts on every path in the same window establish concurrent progress at that resolution. They cannot establish cycle-level overlap.

Each CSV summary field is the median of three trial values, so the median total can differ slightly from the sum of the median components. The min and max columns give the range of the three total rates. CPU Energy, GPU Energy and ANE0 are system-wide IOReport energy estimates. Combined watts and products per joule use their sum without idle subtraction and exclude other laptop components. DCS read plus write bytes estimate system-wide memory traffic, including other apps. Thermal states 0 through 3 mean nominal, fair, serious and critical. A short trial does not establish sustained thermal limits.

## Diagnosing the ANE slowdown

```sh
sh four/run.sh results/new-diagnostic diagnose
python3 four/analyze_ane.py results/ane
```

The diagnostic records 3 trials per condition with 500 ms warm-up and 1.5 s of timing. Mask 8 is ANE alone and 15 adds all competing workers. See [raw data and summary](../results/ane). The ordinary four-engine sweep remains unchanged.

- **base** varies competing workers, the number of synchronous callers sharing one model, and a requested sleep before each prediction. Measured gaps include scheduler wake-up time. The gap is excluded from the prediction time.
- **deep4 and deep8** put four or eight sequential matrix layers in one prediction, clipping intermediate values to [-1,1] to preserve exact integer arithmetic. External input and output sizes stay fixed. The extra layers change the work, so this is a diagnostic control.
- **batch4 and batch8** concatenate copies of the seeded input along the spatial dimension. Each block computes the original product independently with shared weights. All output blocks are checked against NumPy before timing.
- **shared1 and shared8** use IOSurface-backed FP16 input and output arrays and reuse the output. The benchmark checks that Core ML honors the output backing. This does not guarantee that the driver avoids every internal copy. Only one caller uses that buffer.
- **repeat-** runs the three main comparisons in reverse order. Trials are short and machine load varies. Each reported rate is a median of three trial rates. The min and max are included.

Raw `ane` counts completed predictions. In the summary `products_s` multiplies calls/s by depth and batch. The separate `other_products_s` counts work by the three competing engines. Wall time includes the prediction and autorelease pool. Thread CPU time measures just the caller. Their difference includes scheduling delays, Core ML service work, synchronization and hardware execution. It cannot isolate device latency or clock rate. Energy and traffic samples include small boundary differences, and IOReport is system-wide. ANE0 RD and WR are separate from the system's DCS counters. Do not add them to DCS.

### Findings

At one product per call the all-engine run increased mean prediction latency from 465 to 1,384 microseconds (medians across rounds). CPU time of the submission thread rose from 135 to 319 microseconds. The remaining time grew from 330 to 1,065 microseconds. The caller immediately submitted the next job. ANE traffic per job stayed close to 8.6 MB. Even without competitors, requesting 500 microseconds of sleep between calls increased time *inside* a prediction to 2,040 microseconds. This is consistent with sensitivity to scheduling and power management. We did not measure ANE frequency.

With eight dependent layers and fixed external I/O, the ANE retained 93% of its isolated rate under full load. For independent products, shared buffers and a batch of eight raised all-engine ANE throughput from 723 to 3,844 products/s in the first sweep and 721 to 3,576 in reverse order. The other engines gave up some throughput. Combined median rates still rose from 4,912 to 7,686 and from 4,871 to 7,262 products/s. Combined rates use matched trial totals and are omitted for the different deep-layer workload. These estimates apply to repeated inputs and resident weights. Batch latency increased and results varied across runs.
