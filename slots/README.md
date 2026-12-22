# Fixed-size slot memory on Apple silicon

A local MLX fine-tuning experiment inspired by the "Merc KV" fixed-cache posts.
It tests the memory-selection part at the text level: stream a long synthetic log
into a fixed token budget, answer questions about facts planted early, and compare
zero-shot Qwen3-1.7B-4bit with a LoRA adapter trained to read the slots and abstain
when the answer is missing.

This is not a KV-cache implementation. It isolates two questions:

1. How much does the slot-selection policy matter?
2. Can a small Apple-silicon fine-tune make a model use the selected slots reliably?

## Run

Use the existing `runs/qwen/model` and `runs/qwen/env` setup from the lab
experiment. Choose new output directories.

```sh
py=runs/qwen/env/bin/python
"$py" -m slots build runs/slots/data --model runs/qwen/model \
  --train-logs 48 --valid-logs 6 --budget 128
"$py" -m slots train runs/slots/data runs/qwen/model runs/slots/train \
  --iters 120 --batch-size 4 --max-seq-length 256
"$py" -m slots eval runs/slots/data runs/qwen/model runs/slots/train --label base
"$py" -m slots eval runs/slots/data runs/qwen/model runs/slots/train \
  --label ft --adapter runs/slots/train/checkpoints
"$py" -m slots report runs/slots/train
"$py" -m unittest slots.test_slots
```

The builder creates 48 training and six validation logs at 512, 1,024 and 2,048
tokens. Each has four planted 5-digit access codes and two question phrasings per
fact. The slot budget is 128 tokens. Policies:

- **recent**: keep only the last lines that fit the budget.
- **keyword**: BM25-like question overlap over log lines, then fit the budget.
- **salient**: keep lines containing 5-digit codes or code/status words, then fill
  with recent lines.
- **full**: no slot compression, used as a full-context reference.

Training mixes recent, keyword and salient prompts. The target is the code when it
appears in the selected slots and `unknown` otherwise. LoRA trains 12 layers of
Qwen3-1.7B-4bit for 120 updates, batch size 4, max sequence length 256, learning
rate 0.00003, seed 42. Peak MLX memory was 3.84 GB; training took about two minutes.

## Results on the M1 Max

Validation has 48 questions (24 exact, 24 paraphrased). `present` is how often the
gold code was actually in the slots. `slot score` counts the code when present and
`unknown` when absent; `recall` counts only the gold code.

| Policy | Present | Base slot score | FT slot score | Base recall | FT recall |
|---|---:|---:|---:|---:|---:|
| recent | 2/48 | 93.8% | **100%** | 4.2% | 4.2% |
| keyword | 48/48 | 87.5% | **100%** | 87.5% | **100%** |
| salient | 48/48 | 100% | **100%** | 100% | **100%** |
| full | 48/48 | 83.3% | **91.7%** | 83.3% | **91.7%** |

The fine-tune learned to answer from the slots and say `unknown` when the fact
was absent: recent slot score went from 93.8% to 100% while recall stayed 2/48.
It also fixed keyword and paraphrase errors and improved the full-context
reference. The selection policy remains the bottleneck: recent-only 128-token
slots still lose 46 of 48 early facts, and no amount of reading fine-tuning can
recover facts that never reached the slots.

See the [report](../results/slots/report.json), [base
outputs](../results/slots/eval-base.jsonl), [fine-tuned
outputs](../results/slots/eval-ft.jsonl) and [dataset metadata](../results/slots/meta.json).

## Harder word-reference benchmark and learned selector

The first benchmark made the fact lines easy to spot with 5-digit codes and the
word "code". The harder variant uses two-word references (for example "Red
Canyon") and four fact templates without those surface cues. The regex salience
policy therefore falls back to recent lines, while the question is still available
to the query-time keyword policy.

The learned selector is a small MLX logistic regression over hashed unigram and
bigram features (512 dimensions). It scores each log line independently of the
question, so it can run online as a slot writer, and keeps lines scoring above
0.5 before filling remaining budget with recent lines. On 460 validation lines it
found all 32 planted fact lines with zero false positives.

The reversed template ("Reference X is assigned to Y.") caused the remaining
cross-fact confusions. A deterministic slot writer normalization rewrites that
template into the subject-first form ("The access reference for Y is X.") before
the reader sees the slots. Training keeps the raw template mix; evaluation applies
the normalization to every policy, including full context.

```sh
"$py" -m slots.hard build runs/slots-hard-final/data --model runs/qwen/model
"$py" -m slots.hard selector runs/slots-hard-final/data \
  runs/slots-hard-final/selector.safetensors
"$py" -m slots.hard chat runs/slots-hard-final/data \
  runs/slots-hard-final/selector.safetensors --model runs/qwen/model
"$py" -m slots.hard train runs/slots-hard-final/data runs/qwen/model \
  runs/slots-hard-final/train --iters 160
"$py" -m slots.hard eval runs/slots-hard-final/data runs/qwen/model \
  runs/slots-hard-final/train --label base \
  --selector runs/slots-hard-final/selector.safetensors
"$py" -m slots.hard eval runs/slots-hard-final/data runs/qwen/model \
  runs/slots-hard-final/train --label ft \
  --adapter runs/slots-hard-final/train/checkpoints \
  --selector runs/slots-hard-final/selector.safetensors
"$py" -m slots.hard report runs/slots-hard-final/train
```

Validation has 64 questions across eight logs at 512, 1,024 and 2,048 tokens.
The LoRA run used 160 updates, batch size 4, max sequence length 256, learning
rate 0.00003 and 3.84 GB peak MLX memory.

| Policy | Gold in slots | Base slot score | FT slot score | Base recall | FT recall |
|---|---:|---:|---:|---:|---:|
| recent | 2/64 | 79.7% | **100%** | 3.1% | 3.1% |
| keyword (query-time) | 64/64 | 81.2% | **100%** | 81.2% | **100%** |
| salient regex | 2/64 | 79.7% | **100%** | 3.1% | 3.1% |
| learned online selector | 64/64 | 75.0% | **100%** | 75.0% | **100%** |
| oracle | 64/64 | 81.2% | **100%** | 81.2% | **100%** |
| full context | 64/64 | 54.7% | **96.9%** | 54.7% | **96.9%** |

The learned selector matched query-time keyword and oracle for putting the gold
reference in the slots, without looking at the question. With slot canonicalization
and the fine-tune, learned recall reached **64/64 (100%)**, up from 61/64 before
the fix. Keyword and oracle also reached 100%. Full-context recall is 62/64; its
two errors are on prompts far longer than the 256-token training limit, not slot
selection errors. Recent and regex-salient still lose 62 of 64 early facts, so
slot selection remains the dominant bottleneck for those policies.

See the [hard report](../results/slots-hard-final/report.json), [selector
report](../results/slots-hard-final/selector-report.json), [base
outputs](../results/slots-hard-final/eval-base.jsonl) and [fine-tuned
outputs](../results/slots-hard-final/eval-ft.jsonl).

### Full-context fine-tune

The 256-token training limit left two full-context answers at 62/64. The full
context itself was present in every case, so the next run added full-policy rows
to the training set and retained up to 2,304 tokens. Batch size 1 kept the MLX
run within 6.57 GB peak memory and avoided the interrupted batch-size-4 run.

```sh
full=runs/slots-hard-full
"$py" -m slots.hard build "$full/data" --model runs/qwen/model --include-full
"$py" -m slots.hard selector "$full/data" "$full/selector.safetensors"
"$py" -m slots.hard chat "$full/data" "$full/selector.safetensors" \
  --model runs/qwen/model
"$py" -m slots.hard train "$full/data" runs/qwen/model "$full/train" \
  --iters 240 --batch-size 1 --max-seq-length 2304
"$py" -m slots.hard eval "$full/data" runs/qwen/model "$full/train" \
  --label base --selector "$full/selector.safetensors"
"$py" -m slots.hard eval "$full/data" runs/qwen/model "$full/train" \
  --label ft --adapter "$full/train/checkpoints" \
  --selector "$full/selector.safetensors"
```

On the same 64-question validation set, the full-context adapter reached
**64/64 (100%)**. Keyword, learned, and oracle slot policies also remained at
64/64. The base model scored 35/64 on full context, so the improvement comes
from the long-context fine-tune rather than a change to the evaluation data.
The saved outputs are in [the full-context report](../results/slots-hard-full/report.json),
[base outputs](../results/slots-hard-full/eval-base.jsonl), and
[fine-tuned outputs](../results/slots-hard-full/eval-ft.jsonl).

### Faster repeated full-context inference

When several questions use the same long context, `--cache-full` prefills the
static system prompt and memory once, then clones its KV cache for each question.
On a 2,161-token context this reduced follow-up latency from about 1.44 seconds
to 0.37 seconds per question, close to a 4x improvement. The first question
still pays the full prefill cost, so this helps multi-question sessions and
streaming conversations with a stable history.

```sh
"$py" -m slots.hard eval "$full/data" runs/qwen/model "$full/train" \
  --label ft-cached --adapter "$full/train/checkpoints" \
  --selector "$full/selector.safetensors" --cache-full
```

The reusable implementation is in [`slots/fast.py`](fast.py).

The measured M1 Max results use eight questions per context and the fine-tuned
adapter. Times include prompt processing and answer generation.

| Log length | Prompt tokens | Uncached per question | Cached follow-up | Follow-up speedup | Eight-question session speedup |
|---:|---:|---:|---:|---:|---:|
| 512 | 623 | 0.52 s | 0.19 s | 2.8x | 2.2x |
| 1,024 | 1,138 | 0.82 s | 0.20 s | 4.2x | 2.9x |
| 2,048 | 2,161 | 1.49 s | 0.20 s | 7.5x | 4.1x |

The benchmark can be rerun with:

```sh
"$py" -m slots.benchmark_speed \
  --data runs/slots-hard-full/data/logs.json \
  --model runs/qwen/model \
  --adapter runs/slots-hard-full/train/checkpoints \
  --out results/slots-hard-full/inference-speed.json
```

See the [saved measurements](../results/slots-hard-full/inference-speed.json).

## Held-out generalization benchmark

The in-distribution benchmark is saturated, so this transfer check uses unseen
fact templates, unseen question wording, 4,096- and 8,192-token logs, and two
questions whose facts are absent. Evaluation does not apply canonicalization.
The existing full-context adapter is evaluated without additional reader
fine-tuning. The learned selector is fit only on the new benchmark's training
logs.

```sh
"$py" -m slots.generalization build runs/slots-generalization/data \
  --model runs/qwen/model --train-logs 16 --valid-logs 4 --facts 4 --budget 128
"$py" -m slots.generalization selector runs/slots-generalization/data \
  runs/slots-generalization/selector.safetensors
"$py" -m slots.generalization eval runs/slots-generalization/data \
  runs/qwen/model runs/slots-generalization/eval --label ft \
  --adapter runs/slots-hard-full/train/checkpoints \
  --selector runs/slots-generalization/selector.safetensors
```

Each length has 20 validation questions. The existing adapter transfers well to
full context, while the selector and abstention behavior still need work.

| Policy | 4,096-token recall | 8,192-token recall |
|---|---:|---:|
| full context | **95%** | **100%** |
| learned slots | 75% | 85% |
| keyword slots | 80% | 95% |
| oracle slots | 75% | 85% |

The new selector found 13 of 16 held-out fact lines before slot filling. Results
are in [the held-out report](../results/slots-generalization/eval-ft-summary.json),
with raw outputs in [eval-ft.jsonl](../results/slots-generalization/eval-ft.jsonl).
