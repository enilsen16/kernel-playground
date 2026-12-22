# Kernel question lab

Run these commands from the repository root with Python 3.9 or later. Building, checking and scoring data use the standard library. No model, network connection or GPU is required for the quick start.

## First experiment

```sh
python3 -m lab build runs/demo --count 300 --seed 42
python3 -m lab baseline runs/demo runs/demo-guesses.jsonl
python3 -m lab score runs/demo runs/demo-guesses.jsonl runs/demo-score
python3 -m unittest discover -v
```

Use a fresh directory or filename for each output. The baseline learns the most frequent numeric answer per task from training labels, breaking ties by the smallest string. It gives a simple control for an evaluation run. The default split for prediction and scoring is validation.

The default build makes 900 questions about synthetic matrix shapes and 42 about measured M1 Max performance. For example, the four-engine median increased from 4,920.392 to 6,880.071 products per second. The reference for the signed percentage change is 39.83. Prompts supply the numbers needed to solve each question.

### Data layout

- `chat/train.jsonl` and `chat/valid.jsonl` contain user and assistant messages. Use the chat directory for supervised fine-tuning. Keep the test set out of training and checkpoint selection.
- `train.prompts.jsonl`, `valid.prompts.jsonl` and `test.prompts.jsonl` have IDs, task labels and prompts without answers. Only the prompt text is sent to a model.
- `references.jsonl` includes answers, split groups and source lines or generator indices. Keep this file away from the model.
- `manifest.json` records the seed, version, counts, duplicate count, source digests and hashes of generated files. The lab checks hashes when reading these files. Generated runs stay local and are ignored by Git.

Three tasks use the output dimensions, classical dense FLOP count and unpadded storage for FP16 inputs and an FP32 output. The other three use percentage change, products per joule and timing ratios. Efficiency here divides two displayed medians. The benchmark's own efficiency column takes the median of per-trial ratios, which can differ. Questions specify rounding and use the displayed inputs.

The same dimensions and their transposed equivalent share a split. Both sweeps for one engine combination stay together. Matrix timing results hold out whole sizes (3,456 train, 6,912 validation, 13,824 test). Other groups use a stable hash with approximate 80/10/10 allocation. Exact normalized prompt duplicates merge their source lists and label conflicts stop the build. This tests generalization to different numbers within the same templates. It does not test open-ended conversation. The measured subset is small, so read the per-task counts alongside the overall score.

## Evaluate a local model

With a trusted local OpenAI-compatible chat completions server running, substitute its model name and port.

```sh
python3 -m lab infer runs/demo runs/student.jsonl --model student --port 8080
python3 -m lab score runs/demo runs/student.jsonl runs/student-score
```

The client posts to `127.0.0.1` only, one prompt per request, at temperature zero with a 128-token completion limit. Use a server that runs inference locally and returns the final numeric answer without reasoning text. Server configuration determines whether it forwards requests elsewhere. Each completion is saved immediately. If a run stops, partial predictions can still be scored.

Alternatively, answer the prompts with any runtime and write one JSON object per line, such as `{"id":"<prompt ID>","answer":"39.83","model":"student"}`. Use the same optional model name throughout. Order is immaterial. Pass `--split test` to both commands for a final held-out run.

`report.json` gives total and per-task accuracy. `scores.jsonl` links each result to its prompt ID. The grader compares exact numeric values after the requested rounding. Equivalent forms such as 10 and 1e1 match. Units, surrounding prose and nonfinite answers fail. Wrong, invalid and missing predictions all count against accuracy. Unknown or repeated IDs stop scoring.

## Filter a teacher's answers

```sh
python3 -m lab infer runs/demo runs/teacher.jsonl --split train --model teacher
python3 -m lab score runs/demo runs/teacher.jsonl runs/teacher-score --split train
```

Only training scores produce an `accepted.jsonl` chat file. This keeps numerically correct replies and drops mistakes. The generated answers already provide full supervision for these tasks. The teacher run measures how much survives verification. It cannot certify explanations or add knowledge beyond the numeric references.

## Add your own matrix workloads

```sh
printf '%s\n' '{"m":128,"k":4096,"n":11008}' > runs/shapes.jsonl
python3 -m lab build runs/custom --count 0 --shapes runs/shapes.jsonl --source 'my workload' --license 'my own data'
```

Supply positive integer dimensions up to 65,536 for A[m,k] and B[k,n]. Each line must have exactly these three fields. The generator computes the answers itself. The source and license are recorded as supplied. Import only data you have permission to use. A count of zero skips random shapes and retains the measured questions. Use separate evaluations for unrelated public datasets with different answer formats.

## Local Qwen3-1.7B experiment

The optional MLX workflow runs on Apple silicon. It does not require an inference server. The standard library lab still works separately. The first run used Python 3.12 and the [4-bit MLX conversion of Qwen3-1.7B](https://huggingface.co/mlx-community/Qwen3-1.7B-4bit/tree/3b1b1768f8f8cf8351c712464f906e86c2b8269e). To reproduce from scratch with uv, run from the project root.

```sh
mkdir -p runs/qwen
uv venv --python 3.12 runs/qwen/env
uv pip install --python runs/qwen/env/bin/python mlx==0.33.0 mlx-lm==0.28.3 transformers==4.57.3 huggingface-hub==0.36.2
runs/qwen/env/bin/python -c 'from huggingface_hub import snapshot_download; snapshot_download("mlx-community/Qwen3-1.7B-4bit", revision="3b1b1768f8f8cf8351c712464f906e86c2b8269e", local_dir="runs/qwen/model")'
```

Use an existing dataset like runs/v1 or create one with `python3 -m lab build runs/v1`. Use a fresh output directory for the train stage, then reuse it for validation and test.

```sh
runs/qwen/env/bin/python -m lab.qwen train runs/v1 runs/qwen/model runs/qwen/replay
runs/qwen/env/bin/python -m lab.qwen validate runs/v1 runs/qwen/model runs/qwen/replay
runs/qwen/env/bin/python -m lab.qwen test runs/v1 runs/qwen/model runs/qwen/replay
python3 -m lab.qwen_report runs/qwen/replay
```

Training freezes the quantized base and fits rank-8 LoRA adapters in the last 12 transformer layers. It uses Adam with learning rate 0.00003, seed 42, batch size 8, prompt masking and 192 updates. This is 1,536 example presentations with repeats. See the output directory's train.log for progress. MLX logs validation loss on ten full batches before the indicated update. That loss is a diagnostic only.

Validation runs the untouched base and adapters from updates 64, 128 and 192 on all 83 validation prompts. Highest exact answer count wins among adapters, with ties resolved in favor of the earliest. The base remains a separate control even if it beats every adapter. Test compares the selected adapter to the base on 112 held-out prompts. Both use greedy decoding, thinking disabled and a 32-token answer limit. No external calculator is provided. The report also counts predictions within 10% relative error, with invalid or absent responses always failing. Only exact matches count toward selection.

Each step directory contains the adapter weights and configuration. Keep the original base alongside it. The adapter alone cannot generate responses. All large files, model outputs and individual score files live under runs/ and are ignored by Git.

### Teaching Qwen to use a calculator

The second adapter starts from the same untouched base with the same optimizer, training examples and step budget. Each training target is an expression derived from the problem. Its exact value must agree with the numeric reference. Training and validation labels are prepared offline. At inference, the model receives the question plus an instruction to return arithmetic. It never receives the task tag, formula or answer. Both the untuned and tuned models get the same calculator and up to 64 tokens for the expression.

```sh
python3 -m lab.formulas runs/v1 runs/qwen/formulas
runs/qwen/env/bin/python -m lab.qwen train runs/qwen/formulas runs/qwen/model runs/qwen/expression
runs/qwen/env/bin/python -m lab.qwen validate runs/v1 runs/qwen/model runs/qwen/expression --calculator
runs/qwen/env/bin/python -m lab.qwen test runs/v1 runs/qwen/model runs/qwen/expression
python3 -m lab.qwen_report runs/qwen/expression
```

The arithmetic interpreter accepts decimal literals, parentheses, unary minus and the four basic binary operations. It evaluates a restricted syntax tree with rational arithmetic. It never runs Python supplied by the model. It applies the question's two-decimal rounding rule where requested. An expression yielding the wrong result can still be valid syntax, and matching a reference on one input does not prove a general formula.

Because the numeric run informed this follow-up, treat the original test comparison as exploratory. For a separate check after selection, use 30 new shapes disjoint from the first dataset, with matching pairs of familiar and reworded questions. The new dimensions are uniformly sampled from 2 to 2,048. This checks three matrix tasks, not the three benchmark tasks. Results for each pair are correlated.

```sh
python3 -m lab.transfer runs/v1 runs/qwen/transfer
runs/qwen/env/bin/python -m lab.qwen test runs/qwen/transfer runs/qwen/model runs/qwen/expression --recheck runs/qwen/transfer-score
```

Try one question on the Mac with the selected adapter. This uses MLX directly, without an HTTP server. The default requires an integer result. Add `--round` for two decimal places.

```sh
runs/qwen/env/bin/python -m lab.ask 'Multiply a 17 × 23 matrix by a 23 × 41 matrix. How many scalar entries are in the output?'
```
