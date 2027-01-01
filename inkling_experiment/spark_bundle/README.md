# Inkling-2-Mini pruning-recovery bundle (DGX Spark)

Thanks for running this! It is a self-contained experiment: it downloads the public
`thinkingmachines/Inkling-2-Mini` checkpoint (Apache-2.0, not gated, ~20 GB), removes 10% of
its routed experts, then tries to recover the lost quality with a small LoRA + router
fine-tune distilled from the original model. Nothing is uploaded anywhere.

## What you need

- One DGX Spark with Docker + NVIDIA container runtime (the stock DGX OS setup)
- ~100 GB free disk under this folder (`work/`), +20 GB for each extra pruning mask; or point `WORK=/some/big/disk/work`
- Network access to `nvcr.io` and `huggingface.co`

## Steps

Everything works on **one Spark**; extra Sparks just finish sooner. Run these in order, one
at a time. Logs go to `work/logs/`.

```bash
./run.sh build       # ~10 min, builds the container (NGC PyTorch 26.12 + transformers 5.27.1)
./run.sh purge-mask  # builds the PURGE-style reconstruction mask on the dense model
./run.sh preflight   # downloads the checkpoint, slices the 90% student, one forward + backward pass
```

**Please stop after `preflight` and send back `work/logs/` and
`work/runs/main/preflight.json`.** The timings decide how many epochs the real runs use,
so I may send you an adjusted command.

### The real runs

There are eight variants, in priority order. Each one is independent:

| Variant | What changes vs `main` |
|---|---|
| `main` | 90% of experts kept (frequency mask), LoRA + router training |
| `unpruned` | Original 128-expert checkpoint, with the identical LoRA + router training. This is the ordinary fine-tuning control. |
| `purge90` | 90% kept using a PURGE-style Stage-1 reconstruction mask, then the same recovery training |
| `random90` | 90% kept using a deterministic uniform random mask, then the same recovery training |
| `norouter` | router frozen, LoRA only |
| `energy90` | a different choice of which 10% of experts to drop |
| `freq92_5` | 92.5% of experts kept |
| `main_1k` | 4x the OpenFrontier training rows (1,024) for 1 epoch, about the same number of steps |

**With one Spark**, start the queue and leave it. It runs the teacher pass once, then the
variants in order, skips anything already finished, and resumes after an interruption:

```bash
./run.sh queue              # or e.g. ./run.sh queue main norouter to do only the first two
```

**With several Sparks**, run the teacher pass once, copy it out, then give each Spark a variant:

```bash
# Spark 1
./run.sh teacher
rsync -a work/teacher/ spark2:/path/to/bundle/work/teacher/   # same for the others
# (main_1k adds its extra rows to the copied cache by itself)
./run.sh train main

# Spark 2, 3, 4 (after build + the copied work/teacher/)
./run.sh train norouter     # / energy90 / freq92_5 / main_1k
```

On each Spark, when it is done:

```bash
./run.sh results            # writes results-<hostname>.tar.gz (tens of MB)
```

Send back every `results-*.tar.gz`. Everything else in `work/` can be deleted afterwards.

## What it does, briefly

| Stage | What happens | Peak memory |
|---|---|---|
| prepare | Slices expert tensors of the official checkpoint by index (no re-quantization); checks the result bit-exactly against Transformers' own dequantizer | ~35 GB host RAM |
| teacher | Loads the original model (BF16, ~53 GB), caches its top-64 next-token probabilities on 320 training texts, scores it on 128 held-out texts | ~60 GB |
| train | Loads the 90% model (BF16, ~47 GB), trains LoRA on attention + router weights, experts frozen and verified unchanged | ~55-70 GB |
| eval | Scores the pruned model before and after recovery against the original | ~50 GB |

The teacher and student run in separate processes, so they never occupy memory at the same time.

The `unpruned` control uses the original checkpoint directly. It is not sliced and needs no
additional student directory. Its training data, epochs, optimizer, LoRA targets, router learning
rate, and evaluation are identical to `main`. Comparing `main` with `unpruned` tells us whether
the pruned model benefits specifically from recovery or simply benefits from ordinary fine-tuning.

The `random90` control keeps 115 of 128 experts in every layer using a fixed seed (`20270101`).
It has the same pruning budget as `main` and `purge90`, so the three masks can be compared without
confounding the amount of pruning.

### PURGE-style mask

`purge90` is an adaptation of the Stage-1 idea from [PURGE](https://arxiv.org/abs/2612.50731)
for Inkling-2-Mini. It captures dense expert outputs on a small calibration sample, scores
candidate deletions under Inkling's native top-k rerouting and gate renormalization, and greedily
removes the experts with the smallest weighted reconstruction increase. Answer/reasoning tokens
receive higher weight than prompt tokens. A fixed random projection keeps the search bounded.

This is a runnable Stage-1 approximation, not a claim to reproduce PURGE's full convex relaxation
and swap refinement. The mask is generated automatically by `train purge90` if it is missing.
It is more expensive than the frequency mask because it loads the dense model and evaluates every
expert on a small calibration sample.

**Data** (in `data/`, all small): training uses 64 project calibration texts plus 256 examples (1,024 for `main_1k`) from
[OpenFrontier-10K](https://huggingface.co/datasets/aimar00/OpenFrontier-10K) (MIT); evaluation uses 64
project held-out examples plus 64 separate OpenFrontier examples, reported separately. No other downloads
besides the model.

## If something fails

Just send the log from `work/` — every stage fails loudly with a message rather than
silently producing garbage. Useful knobs (pass after the stage name):

- `./run.sh preflight --no-gradient-checkpointing` (faster if memory allows)
- `./run.sh train main --epochs 1` (shorter run)
- `./run.sh train main --force` (restart that variant's training from scratch)
