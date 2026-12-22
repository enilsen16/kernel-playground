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
