<img src="assets/icon.svg" width="64" height="64" alt="">

# Kernel-playground

Created in [T3 Code](https://t3.codes).

## Fast matrix multiplication on M1 Max

This experiment reproduces the six square CPU cases in [Table 1 of Greg Sidebottom's paper](https://arxiv.org/html/2611.38484v1#S1.T1).
Each case times the same input three ways.

- **classical** calls Apple Accelerate directly.
- **auto** lets the author's planner select a sequence of block multiplications using measurements from this Mac.
- **plan** runs the exact sequence and stream counts printed in Table 1 for the M4 Pro.

Both fast methods still use Accelerate for the smaller matrix products. The experiment measures a single large dense matrix product. Model inference and GPU performance are outside its scope.

### Reproduce

On Apple silicon with Python 3, Git and Xcode Command Line Tools, run the following in a quiet session. The full run uses several GB of memory and can take tens of minutes. Choose a new output directory each time.

```sh
python3 reproduce.py results/new-run
```

The script fetches pinned revisions of [fastmm](https://github.com/gsidebottom/logic/tree/cf93ec591556faab6d5d651b8ddb3e800184a323/matmul/fastmm) and [PLinOpt](https://github.com/jgdumas/plinopt/tree/73d163f9df38881ceede0912782d09694e1f87b6) into a temporary directory. That PLinOpt revision still has the 262-operation programs used in the paper. The author’s generator and C benchmark run unchanged. Compilation targets `apple-m1` with `-O3 -ffp-contract=off`. Calibration and logs stay in the output directory.

To rebuild the CSV from the included logs without downloading or benchmarking anything, run `python3 reproduce.py --summarize results/m1-max`.

### Reading the results

The [raw logs and calibration](results/m1-max) and [summary CSV](results/m1-max/summary.csv) are from an Apple M1 Max with 64 GiB, macOS 15.8.3 and Apple clang 17.0.0. The script calibrates at 13,824 separately per precision. Each method gets a warm-up. Timing uses five interleaved rounds at 3,456 and at 6,912 FP32, three elsewhere. The comparison is limited to three methods per case, without the paper's wider sweep of alternatives.

- Compare `min_speedup` with `paper_speedup` for Table 1. Each machine uses its own Accelerate baseline. A higher speedup on one chip does not imply a shorter runtime across chips.
- `med_speedup` uses medians. Both speedups divide Accelerate time by method time using the printed seconds, so rounding can differ slightly from the benchmark's internal calculation.
- `error_ratio` divides the method's normalized maximum absolute error by Accelerate's. Below 1 means less error. The benchmark uses the default uniform inputs and seed, with `FMM_EXACT=1` for an FP64 reference for FP32 and a compensated double-double reference for FP64. Accuracy on these inputs does not guarantee accuracy on differently scaled matrices.

### Findings on this Mac

The local planner beat Accelerate in all six cases, with lower error on the benchmark inputs. At 13,824 it cut median time from 2.9992 to 1.4775 seconds in FP32 and from 15.0984 to 4.9592 seconds in FP64. The corresponding best-time ratios were 2.01× and 2.55×. The paper's fixed plans gave lower error than the local plans at this size in both precisions.

The original FP64 baseline varied noticeably. A separate [five-round timing repeat](results/m1-max/recheck-f64.log) at 13,824 with the same calibration gave medians of 14.5190 and 4.9164 seconds (2.95×). The script runs this check last without recomputing the reference. It stays separate from the six primary comparisons.

## Four-engine experiment

[Benchmark and protocol](four/README.md) · [Raw samples](results/four-m1-max/trials.csv) · [Results](results/four-m1-max/summary.csv)

On the M1 Max all four workloads completed products in every one of 24 shared sampling windows. For independent 1024 × 1024 products the fastest combination was AMX + GPU + ANE at 5,639 products/s (range 5,593–5,684). Adding four NEON workers reduced the median to 4,920/s (3,769–4,993), while combined CPU, GPU and ANE power rose from 66 to 75 W. The ANE used FP16 with fixed weights and the other paths used FP32. These short, mixed-precision throughput tests measure concurrent jobs, not single-model latency.

### Optimized rerun

With shared buffers and eight products per ANE request, AMX + GPU + ANE won all three rounds. It reached a median 9,073 products/s (9,002–9,077), up 61% from the original 5,639. All four reached 6,880 products/s (5,095–8,587), up 40% from 4,920. ANE alone led in estimated energy efficiency at 648 products/J. The [optimized results](results/four-optimized/summary.csv) and [individual samples](results/four-optimized/trials.csv) use the [same timing protocol](four/README.md) as before. The sweeps ran separately. The optimized run used AC power. The mixed precision and reused inputs limit extrapolation to other workloads.

## Training data and evaluation

[Kernel question lab](lab/README.md) generates checked matrix problems and questions from the M1 Max measurements. Run `python3 -m lab build runs/demo` from the repository root to create a new dataset, then use the [quick start](lab/README.md#first-experiment) to score a baseline or local model.

### Teaching Qwen3-1.7B on the M1 Max

We trained two 4-bit MLX LoRA adapters locally on the same 747 examples, selecting each by exact accuracy on 83 validation questions. The [direct adapter](results/qwen/direct.json) got 1/112 exact answers. The [expression adapter with a restricted calculator](results/qwen/calculator.json) got 110/112. Its two errors used the matrix dimensions in a speedup ratio. The untuned model produced no accepted calculator expressions under the strict output contract. This measures formatting and task-specific formula selection along with arithmetic.

The follow-up design was informed by the direct test result. In a [separate paired check](results/qwen/transfer.json) on 30 unseen matrix shapes, the frozen expression adapter scored 90/90 with familiar wording and 89/90 with rephrased questions. This check covers three fixed types of matrix problems. See [reproduction and local inference](lab/README.md#local-qwen3-17b-experiment) for the training recipe and a command to try the adapter.

## Fast weight memory on MLX

[Run the Qwen3.5-4B memory experiment](memory/README.md) on Apple silicon.

## Fixed-size slot memory

[Run the Qwen3-1.7B slot-memory fine-tuning experiment](slots/README.md) on Apple silicon.
With a learned online selector, canonicalized slots and a 160-update LoRA adapter,
the slot policies reached 64/64 validation recall. A follow-up full-context run
trained on 2,304-token examples and reached 64/64 as well.
The held-out 4K/8K transfer check reached 19/20 and 20/20 full-context recall.
