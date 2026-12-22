# Fast Weight External Memory on Apple silicon

Native MLX inference port of [FWEM](https://arxiv.org/abs/2612.27029).
Adapted from [the authors' PyTorch implementation](https://github.com/sdkyuanpanda/FWEM/tree/34175c7ee4b3d4694235a4fab6804b466e0a5764),
copyright 2026 Samuel Yuan, Hongning Wang and Kaku Benti, under the [Apache 2.0 license](LICENSE).
The published adapter targets Qwen3.5-4B. The earlier Qwen3-1.7B lab uses a different architecture.

## Run from the repository root

Setup once with Python 3.12 on Apple silicon. The model downloads total about 10 GB.
Skip setup when using the existing environment and cache on this laptop.

```sh
python3.12 -m venv runs/fwem/mlx
py=runs/fwem/mlx/bin/python
"$py" -m pip install -r memory/requirements.txt
"$py" -m memory.assets
```

Test and run offline. Give each demo a fresh directory.

```sh
py=runs/fwem/mlx/bin/python
"$py" -m unittest memory.test_memory
sh memory/demo.sh runs/fwem/trial1
"$py" -m memory ask --store runs/fwem/trial1/example.safetensors --compare \
  "Where was the backup calibration key for Observatory Delta moved?"
```

To use your own documents, write to a new file each time. Keep stores private like the source documents.

```sh
py=runs/fwem/mlx/bin/python
"$py" -m memory write notes.txt runs/fwem/notes.safetensors
"$py" -m memory write more.txt runs/fwem/updated.safetensors --append-from runs/fwem/notes.safetensors
"$py" -m memory ask --store runs/fwem/updated.safetensors "What changed?"
```

## What gets saved

Each write processes up to 4,096 document tokens followed by 10,240 neuron embeddings.
The writer updates two float32 matrices totaling 200 MiB. The source text and Qwen cache
are discarded. Each question gets a fresh cache. The learned gate can insert up to 64
memory vectors consecutively and 128 in total. Greedy decoding stops after 48 output
tokens or an end token. Both conditions use the same 152 LoRA projections.

The initial random matrix matters. NumPy reproduces the seed-zero CPU random sequence
using MT19937 and Box–Muller. Across the full matrix the maximum absolute difference
from a one-time PyTorch reference export was 5.03e-8. All neural operations run in MLX.
The port uses cached 512-token blocks and splits the writer's noncausal attention by
query rows. Numerical parity with the full reference model has not been established.

## M1 Max smoke test

[Raw outputs and timings](../results/fwem) include blind, example and swapped runs.
Each question was identical across the three conditions. The first two questions
were chosen after exploratory trials with the original note, so this is a demonstration,
not a held-out accuracy estimate. Scoring requires the entire expected value in the
answer. The telescope color was deliberately omitted and excluded from the score.

The blind run recovered none of the three facts. The first store returned Vault 7B and
Copper Finch but missed Locker 42. The second returned Silver Otter but replaced
Vault 3C and Locker 19 with Vault 39 and Locker 39. All three runs invented a color.
Timings exclude loading and serialization. Peak bytes are MLX allocations during the
write process, including model loading. No long-context benchmark was run.

The earlier write.json, answers.jsonl and brief.jsonl files used MLX random initialization.
seed.jsonl used the reference CPU draw. The final demo uses the NumPy reconstruction.

## How many station assignments survive?

Run the cumulative benchmark and the smaller independent writes from the repository root.
Each output directory must be new. The six local snapshots take about 1.2 GiB in total.

```sh
py=runs/fwem/mlx/bin/python
"$py" -m memory.capacity runs/fwem/cumulative
"$py" -m memory.capacity --small runs/fwem/small
"$py" -m unittest memory.test_capacity memory.test_memory
```

[capacity.py](capacity.py) samples 1,000 unique station names and 1,000 unique
two-word call signs without replacement, pairing them with a fixed seed. Each line
has the same format, for example “Bright Grove station's radio call sign is Scarlet Horse.”
The question includes the station name. A hit requires both call-sign words together
and in order, ignoring case and punctuation, within a 12-token answer.

The cumulative run writes 10, then 90, then 250 + 250 + 250 + 150 assignments.
It saves and reloads the two matrices at each checkpoint and asks about positions
1–10 every time. At 100 and 1,000 it also probes the middle ten and final ten.
The same 50 distinct questions are asked without any store. The first ten are
also tested with the log directly in the prompt and no store. Each query starts
with a fresh cache. After poor results at ten, we added independent single-write
trials for the first one, two and five assignments. These reuse the same controls.

Each records.jsonl contains write timings and per-question outputs. Positions
are one-based. Write seconds exclude model loading, saving and reloading.

### Results on M1 Max

The [cumulative run](../results/fwem/capacity.jsonl) scored 0/10, 0/30 and 0/30.
All 70 answers used memory, averaging 10.8, 47.9 and 55.9 reads respectively.
None reached the output limit. Direct context scored 10/10 and blind scored 0/50.
Writing 12,563 document tokens took 138.2 seconds total. Every saved snapshot was
209,715,512 bytes. The [small runs](../results/fwem/capacity-small.jsonl) scored
0/1, 0/2 and 0/5. At two, both answers were “Scarlet Goose”, combining words from
“Scarlet Horse” and “Crystal Goose”.

An [exploratory rephrasing](../results/fwem/rephrase.jsonl) changed the word order
and requested a few words. It recovered Scarlet Horse at one and missed all 17
probes at two, five and ten. Run it on the existing snapshots with
`"$py" -m memory.rephrase runs/fwem/small runs/fwem/cumulative`.

This measures free recall of similar arbitrary pairs in one synthetic log.
The low initial recall prevents estimating a forgetting rate or a general capacity.
See the reference check below for the 10-fact store.

## Four-choice recognition

Run these after the capacity tests. Inputs are the saved matrices, and each output
file must be new. The runs use the same questions and choices.

```sh
py=runs/fwem/mlx/bin/python
"$py" -m memory.recognition runs/fwem/small runs/fwem/cumulative runs/fwem/auto.jsonl
"$py" -m memory.recognition runs/fwem/small runs/fwem/cumulative runs/fwem/fixed.jsonl --fixed-reads 8
"$py" -m unittest memory.test_recognition
```

[recognition.py](recognition.py) uses the same station probes as free recall.
Each question has four distinct call signs. At five facts and above all choices
occur in the store, so recognizing a familiar call sign alone cannot solve it.
At one and two facts we fill the remaining slots from the first four assignments.
Those trials are easier and cannot establish that Qwen learned the associations.

We randomize distractors and correct slots with a fixed seed. Each prompt is repeated
with the options rotated by two places, moving the correct letter. The first ten
questions stay identical across the 10, 100 and 1,000 stores. There are 78
station/checkpoint pairs and 156 presentations, with repeated stations and orders.
Treat scores as descriptive. They are not 156 independent tests.

After the standard chat prompt the model picks the highest logit among the single
tokens A, B, C and D. Each JSON line includes the four raw logits in that order,
the selected letter and the number of reads. The blind condition uses the same
adapter and prompt without a store. Identical blind prompts reuse their result.
For the 10-fact stage a control prepends all ten lines of the log with no store.
The first pass used the learned gate. After observing skipped reads we added a
second exploratory run with eight memory vectors inserted before the choice.

### M1 Max recognition results

[Automatic](../results/fwem/recognition.jsonl) skipped memory on all 156 presentations
and exactly matched blind logits (37/156 correct). [Eight reads](../results/fwem/recognition-fixed.jsonl)
changed 61 choices and scored 33/156. Correct in both orders fell from 5/78 to
2/78. The direct-text control scored 20/20. With 1,000 facts, forced reads scored
15/60, equal to the expected chance rate. These data do not establish a capacity
limit. The following comparison checks the 10-fact case.

## Reference check on the M1 Max

The [30-prompt replay](../results/fwem/validation-suite.jsonl) uses independent
writes of the same first ten assignments. Top-level fields are upstream PyTorch
on MPS. The mlx field uses the local MLX store. All 30 token sequences and initial
gate decisions matched. The implementations gave identical answers on 9/10 free
responses and 19/20 letter choices. Both scored 0/10 and 4/20 respectively, and
neither performed any multiple-choice reads. Each station appears in two orders.
The reference uses the authors' greedy decoder for free recall. For choices we
compare A–D logits at the first emission, matching the local recognition protocol.
All initial choice gates were negative, so no later decode step was needed.

[Tensor measurements](../results/fwem/validation.json) cover all 32 Qwen layer
outputs on the first free and first choice prompts and the entire 10,240-neuron
write. Arrays of two scalars list MLX then PyTorch. Relative L2 is the norm of
the difference divided by the reference norm. With reference inputs, reader
tokens and writer updates differ by less than 1e-6 in relative L2. Across the
whole write, W1 and W2 updates differ by 1.43% and 1.88%. Repeating the MLX
write reproduced the previously saved matrices exactly. Small differences can
change answers. For Bright Grove, MLX tied C and D at 23.75 and picked C. The
reference scored D at 23.875 and picked it. The correct answer was B.

Transformers adds one to Qwen RMSNorm weights in float32. MLX-LM folds the
offset into the loaded low-precision weights. The fp32_norm diagnostic restored
the reference precision for 81 norms, keeping the original MLX store fixed. It
resolved that tie but still matched 28/30 answers overall. We kept the stock
MLX-LM behavior. This check does not cover multi-write drift, CUDA or paper benchmarks.

### Reproduce the comparison

Use the pinned assets above and the existing runs/fwem/capacity1/10.safetensors
snapshot. If missing, run the cumulative experiment with runs/fwem/capacity1 as
its output directory. The reference environment is separate and only needed to
regenerate fixtures. To create it on a fresh checkout use the following commands.

```sh
git clone https://github.com/sdkyuanpanda/FWEM.git runs/fwem/upstream
git -C runs/fwem/upstream checkout 34175c7ee4b3d4694235a4fab6804b466e0a5764
python3.12 -m venv runs/fwem/env
runs/fwem/env/bin/python -m pip install torch==2.16.0 transformers==5.27.1 peft==0.22.0 -e runs/fwem/upstream
```

The following commands regenerate the local fixtures and both reports.

```sh
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
runs/fwem/env/bin/python -m memory.reference
runs/fwem/env/bin/python -m memory.reference --suite
runs/fwem/mlx/bin/python -m memory.validate
runs/fwem/mlx/bin/python -m memory.check_suite
```

## BABILong QA1 at 16K

This reproduces the **FWEM** entry of [Table 19a](https://arxiv.org/html/2612.27029v1)
on [BABILong](https://huggingface.co/datasets/RMT-team/babilong). Use the MLX setup
above and the pinned upstream checkout for its prompt template and scoring functions.
Only the optional reference input check requires the separate PyTorch environment.

```sh
curl -fL https://huggingface.co/datasets/RMT-team/babilong/resolve/main/data/qa1/16k.json -o runs/fwem/qa1-16k.json
py=runs/fwem/mlx/bin/python
"$py" -m memory.babilong runs/fwem/qa1-trial.jsonl
"$py" -m memory.babilong_report runs/fwem/qa1-trial.jsonl
```

[The runner](babilong.py) checks the file's SHA-256, evaluates the 100 stories in
source order and flushes each JSON line for resume. Use a new output path for
a fresh run. For a quick check add `--limit 5` and omit the report until all 100
are complete. Each story starts fresh. The model retains the trailing 8,192
Qwen tokens, plus prompt formatting. Older tokens are written in blocks of up to
4,096. The gate uses a zero logit threshold. Greedy generation stops at 20 tokens
or the first end marker. The authors' scorer checks the first sentence for the
correct location and excludes answers that name another eligible location.

The first memory read triggers the independent prefix write. A gate decision
depends only on the current hidden state, so an unread store can be omitted.
The no-read control keeps the FWEM LoRA adapter and disables memory access.
It uses an independent copy of the prompt cache when the gate opens, and
otherwise shares the identical output. This isolates the effect of reading
the store. The paper's separate Window baseline uses the unadapted model.
Elapsed times include the control and omit unused writes, so they cannot
be compared directly to the paper's latency numbers.

To check all evicted and retained prompt token IDs against the authors' harness
and rerun the first read and no-read cases with writes performed up front, run

```sh
runs/fwem/env/bin/python -m memory.check_babilong
"$py" -m memory.check_babilong --check runs/fwem/qa1-trial.jsonl
```

[The diagnostic report](babilong_report.py) identifies explicit movement facts
for the person in each question after inference. It verifies that the final
movement agrees with the gold location for every story and that the complete
fact is in the identified portion of the text. This breakdown is a local
analysis, separate from the published aggregate.

### M1 Max result

[All 100 responses](../results/fwem/babilong.jsonl) and [paired summary](../results/fwem/babilong-summary.json)
give 67/100 with FWEM, matching the published 67%. Opening gate probability
averaged 0.377 and reads averaged 2.35 (paper 0.38 and 2.3). All prompt and
eviction IDs matched upstream. Write-first and independent no-read replays
matched the logged answers, read counts and token lengths on examples 000 and 004.
The run took 49 minutes 45 seconds of summed per-story time including some
contention with validation. It performed 56 writes across 28 stories.

The latest movement was outside the window in 25 stories. Qwen read memory on
all 25, getting two correct versus zero with reads disabled. Both corrected
answers were “kitchen”. On the 75 remaining stories, it consulted memory three
times and scored 65/75 versus 66/75. This one-question net gain cannot establish
a reliable improvement. The 66% control happens to equal the paper's Window
score but uses different weights.

## Training a small FWEM reader adapter

The [story generator](reader_data.py) creates 24 training and six validation
stories with four characters, each moving twice. Each person ends up in each
room four times during training and once during validation. No BABILong stories
or answers enter the optimizer. Synthetic questions use the authors' QA1 prompt
with an empty visible context. Only the saved FWEM matrices contain the story.

[Training](train_reader.py) updates two rank-eight residual projections in the
reader, one on the query and one on the output (81,920 float32 parameters).
Qwen, its existing LoRA, the writer, the stored matrices and the gate weights
stay frozen. Gradients flow through Qwen to the reader. During training the
differentiable MLX recurrence and explicit grouped-query attention replace
the inference kernels. The loss combines the room tokens' mean cross entropy,
0.2 times the full answer loss and 0.2 times a gate loss favoring four initial
reads. The optional `--contrastive` flag adds an InfoNCE term between the same
question read from the correct store and a store where that person ends in a
different room, and averages the two answer losses. This is a local experiment
with teacher forcing. It does not reproduce the paper's full training procedure.

There are 96 questions per epoch. Adam uses a learning rate of 0.0003 with
global gradient norm clipped to 1, one example per step. The training seed is
42. Validation uses greedy generation with the original learned gate and up to
20 answer tokens. The highest-scoring trained checkpoint wins, with ties going
to the earliest epoch. The original reader remains the default.

### Reproduce

Run after the MLX and upstream setup above, with the recorded BABILong baseline
in results/fwem/babilong.jsonl. Choose a new experiment folder. Allow about
12 GiB of disk space for the 30 synthetic stores and 28 benchmark stores.
The [evaluation script](eval_reader.py) caches these locally for later experiments.

```sh
export FWEM_READER_DIR="$PWD/runs/fwem/reader-repeat"
py=runs/fwem/mlx/bin/python
"$py" -m memory.reader_data
"$py" -m memory.train_reader
"$py" -m memory.eval_reader validate
"$py" -m memory.eval_reader benchmark
"$py" -m memory.reader_report
"$py" -m unittest memory.test_reader
```

For contrastive training, use a new experiment folder and add `--contrastive` to
the training command. The default weight is 1 and the temperature is 0.1.

```sh
"$py" -m memory.train_reader --contrastive
```

To try the selected adapter on this laptop, pass it explicitly when asking a
question. The adapter and the store are separate files.

```sh
runs/fwem/mlx/bin/python -m memory ask --reader runs/fwem/reader-training/epoch-1.safetensors \
  --store runs/fwem/reader-training/24.safetensors "Where is Mary?"
```

The adapter only changes computations after a read. For each of the 28
BABILong cases with a read, we regenerate both answers from the same prompt
cache and store. The other 72 are identical by construction, so we carry
their recorded answers forward. The [report](reader_report.py) checks original
replays, counts paired wins and losses, and reassigns the six validation
stories in all 720 orders. For each person, the question is identical across
stories, so reassigning the generated answers reproduces the corresponding
memory swaps. These permutations include the original ordering and fixed points.

### First reader training run on the M1 Max

Training took 191 seconds for 288 optimizer steps, excluding store preparation,
model loading and evaluation. Peak MLX allocation was 10.2 GiB. Mean loss went
from 3.216 to 2.472 to 2.209. The original reader scored 4/24 on synthetic
validation. The three checkpoints scored 5, 4 and 3, so epoch one was selected
before the benchmark. Of 720 permutations, 192 matched its five correct answers.

[Paired benchmark results](../results/fwem/reader-babilong.jsonl) show one gain
and no losses. The extra correct response was story 096, where Sandra's move to
the garden was still visible. The selected adapter scored 68/100 versus 67/100
originally. For the 25 evicted cases both got 2/25, matching a constant kitchen
guess. The adapter answered kitchen 22 times versus 13 originally, and made 324
reads versus 224 on those cases. This run gives no evidence of better retrieval.
All 28 original replays matched. The adapter remains opt-in.

See the [losses](../results/fwem/reader-loss.jsonl), [validation outputs](../results/fwem/reader-validation.jsonl)
and [report](../results/fwem/reader-report.json). The short synthetic stories
differ substantially from the long, noisy benchmark inputs. The benchmark was
previously inspected, so these results are exploratory.

### Contrastive reader training on the M1 Max

The contrastive run used the same stores, optimizer, seed and three epochs. Each
step reads both the correct store and a same-person, different-room negative
store, so it took 645 seconds for 288 updates with 10.8 GiB peak MLX allocation.
Mean loss went from 2.863 to 2.265 to 2.114. Validation scored 7, 5 and 5 of 24
for epochs one to three, against 4/24 for the original reader, so epoch one was
selected. Only 8 of the 720 story permutations matched or beat its seven correct
validation answers.

[Paired benchmark results](../results/fwem/reader-contrastive-babilong.jsonl)
show three gains and no losses: 70/100 versus 67/100 originally. The evicted
cases improved from 2/25 to 4/25, with two gains and no losses; the extra correct
answers were story 017 (office) and story 030 (garden). The visible cases scored
66/75 versus 65/75. The trained reader made 374 reads versus 235 originally and
356 versus 224 on evicted cases. It still answered kitchen on 16 of the 25
evicted cases, up from 13 originally, so contrastive training improved paired
recall but did not remove the kitchen prior. All 28 original replays matched.
The adapter remains opt-in.

See the [losses](../results/fwem/reader-contrastive-loss.jsonl), [validation
outputs](../results/fwem/reader-contrastive-validation.jsonl) and
[report](../results/fwem/reader-contrastive-report.json).
