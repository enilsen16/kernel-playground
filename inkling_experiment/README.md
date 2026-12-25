# Inkling 2 Mini experiment

Initial scaffold for the zero-training MoE capacity experiment described in the project plan.

The scaffold is stdlib-only and safe to run before installing an ML runtime. It validates the pinned model contract, writes deterministic manifests, emits the parity input manifest, and generates split manifests. Model-specific pruning and runtime execution remain explicit TODO boundaries.

## Model contract (pinned revision)

`configs/baseline.json` is pinned to `thinkingmachines/Inkling-2-Mini-Base` at commit `b733a3f3232b24bf3f8015d80ca16705d972d40a` and records the architecture verified from the checkpoint config:

- 24 decoder layers, hidden size 2304, 24 attention heads / 8 KV heads, head dim 128.
- 128 routed experts per layer, top-8 routing, no shared experts, expert intermediate size 1152.
- Looped core layers `[6, 18)` (layers 6 through 17) with `loop_passes = 3`, gate rank 64, giving 48 layer applications per token.
- Attention, embeddings, LM head, and vision weights are preserved (`preserve_*` flags must be true for the required text-side components).
- Budget ladder `[1.0, 0.85, 0.70, 0.55, 0.40]` with at least 8 live experts so top-8 routing remains valid.

Validate both config files with useful aggregated errors:

```sh
python3 scripts/validation.py
```

## Milestone 0: manifest and parity interfaces

Create a deterministic metadata manifest without downloading the 20 GB checkpoint:

```sh
python3 scripts/01_download_and_verify.py --model thinkingmachines/Inkling-2-Mini-Base --out results/baseline_manifest.json --offline
```

By default `01_download_and_verify.py` queries the Hugging Face API for the pinned revision's metadata and falls back to the built-in snapshot when the network is unavailable. Use `--offline` for a fully deterministic metadata manifest, or `--local-dir /path/to/checkpoint` to hash every local file, verify the safetensors index, and report missing weight files. The manifest contains:

- `model_id`, `requested_revision`, `resolved_revision`, `metadata_source`.
- `architecture` and the checkpoint `model_config` summary.
- `checkpoint.download_status` (`not_downloaded`, `local_complete`, or `local_incomplete`), expected files, local file hashes, and index summary.
- `backend.status = "not_wired"` with detected package availability and a TODO for wiring Transformers, vLLM, or SGLang.
- `verification` checks and errors; no timestamps or volatile fields are included.

Emit the real parity-input manifest (fixed text prompts, deterministic PNG image cases, decoding settings, and logits/token/router comparison contract):

```sh
python3 scripts/02_runtime_parity.py --config configs/baseline.json --out results/parity_inputs.json --dry-run
```

Dry-run is the default and requires no `torch` or `transformers`. `scripts/parity.py` defines the `ParityBackend` interface plus `dry-run`, `transformers`, `vllm`, and `sglang` adapters. `--execute --backend transformers` is opt-in and loads a local checkpoint only (`--local-dir` / `--checkpoint`); it never downloads weights. When dependencies or the local checkpoint are absent it writes a `blocked` manifest with a clear missing-package/missing-checkpoint error and exits non-zero. The adapter captures final-token logits, greedy tokens, and router top-k selections per layer/loop pass. Baseline parity invocation:

```sh
python3 scripts/02_runtime_parity.py --config configs/baseline.json \
  --execute --backend transformers --local-dir /path/to/checkpoint \
  --out results/baseline_parity.json
```

The comparison helper supports logit metrics (`max_abs`, `mean_abs`, `cosine`, `relative_l2`) and greedy-token exact match.

## Milestone 1: split manifest generation

Create deterministic split manifests and empty JSONL placeholders:

```sh
python3 scripts/03_build_calibration.py --out data --seed 42
```

The script creates `calibration.jsonl` and one `<group>_eval.jsonl` file for each group (`reasoning`, `tools`, `trivia`, `multimodal`, `long_context`) only when missing, never overwrites existing data, validates populated JSONL records as JSON objects, and records record counts and SHA-256 hashes in `data/split_manifest.json`. Dataset ingestion and group-disjointness verification remain TODO.

## Router statistics and expert scoring

`04_collect_router_stats.py` loads a local checkpoint through Transformers (never downloading weights) and runs calibration JSONL records. It registers forward hooks on `Inkling2LoopTopKRouter` and `Inkling2LoopExperts`:

- Selected expert indices come from the router forward output, i.e. top-k over `scores + e_score_correction_bias`, not recomputed from raw logits.
- Per-expert activation energy is `sum ||routing_weight * expert_output||_2^2` over routed token selections, split by layer and loop pass.
- Stats record token visits, router calls, selection counts, pass accounting, checkpoint/config/calibration hashes, and explicit model/revision provenance.

```sh
python3 scripts/04_collect_router_stats.py \
  --config configs/baseline.json --data data/calibration.jsonl \
  --local-dir /path/to/checkpoint \
  --model thinkingmachines/Inkling-2-Mini \
  --revision 5703cc202c340ac1bfcaa761345d5fd4cfc1d21c \
  --out results/router_stats.json
```

Pass `--model` and `--revision` explicitly for non-Base checkpoints. With no local checkpoint, missing packages, or an incomplete checkpoint, the script writes a `blocked` manifest and exits non-zero. Model loading can be memory-heavy; on memory-constrained hosts the forward pass may be interrupted before stats are written.

`05_score_expert_importance.py` validates the replayable stats (all layers/experts, per-pass sums, token/call/selection accounting, finite non-negative energy, explicit provenance) and writes rankings JSON plus complete 3072-row `layer,expert,score` CSVs for `frequency` and `energy`:

```sh
python3 scripts/05_score_expert_importance.py \
  --stats results/router_stats.json --out results/rankings.json \
  --csv-dir results
```

Compare the two measured rankings against Neutrino-2 rates with explicit provenance (expert-ID alignment remains unverified unless confirmed against source checkpoint ordering):

```sh
python3 scripts/compare_neutrino.py --rates results/neutrino_rates.csv \
  --scores results/frequency.csv --scores-provenance results/rankings.json \
  --out results/neutrino_summary_frequency.json
python3 scripts/compare_neutrino.py --rates results/neutrino_rates.csv \
  --scores results/energy.csv --scores-provenance results/rankings.json \
  --out results/neutrino_summary_energy.json
```

## Backend TODO boundaries

Scripts `06_build_nested_masks.py` through `12_make_report.py` remain skeleton stages. They currently write explicit `* TODO` status markers:

- `06`–`07` can consume `05` rankings and `configs/budgets.json`.
- `08`–`09` need checkpoint export and reload/routing/numerical-stability checks.
- `10`–`12` need the fixed behavioral benchmark suite and failure/report aggregation.

## Tests

```sh
python3 -m unittest discover -s inkling_experiment/tests -v
```

## Neutrino-2 allocation analysis

From the experiment directory, reproduce the measured allocation table and summary with Python 3.

```sh
python3 scripts/neutrino_rates.py --out results/neutrino_rates.csv
python3 scripts/compare_neutrino.py --rates results/neutrino_rates.csv --out results/neutrino_summary.json
```

The CSV reports measurements from [Fermion Research's Neutrino-2 server checkpoint](https://huggingface.co/FermionResearch/Neutrino-2/tree/e87d1b65e4c7826f1b94d3e6a7d904edee421da0) under the [Fermion Community License](https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md). Use for comparison only. The extractor checks a pinned header prefix and the 48 individual array digests. Expert IDs are zero-based array positions. Payload bits per weight equal rate divided by four, checked against packed byte counts for each layer, projection and rate. The combined mean weights gate/up twice as heavily as down. Scales and auxiliary storage are excluded.

For independent scores, add `--scores scores.csv` to the second command and use a distinct output path. Supply one row for every physical layer and expert, with columns `layer,expert,score` (higher is more important) or `layer,expert,rank` (1 is best). Aggregate loop passes before comparison. Confirm expert ordering against the source checkpoint first. Fermion names Inkling-2-Mini as its parent, while our baseline targets Inkling-2-Mini-Base. Matching numeric indices alone cannot verify alignment.

The report averages within-layer Spearman correlations with average ranks for ties. Constant vectors produce null and are excluded from the reported layer count. The gu_vs_dn metric compares only Fermion's two allocations.

### MLX pilot on Apple Silicon

The original Transformers loader can expand Inkling's `modelopt` checkpoint when native quantization is unavailable. On Apple Silicon, use the MLX-LM Inkling support branch and an MLX conversion that preserves the routed experts' native quantization.

Install the supported branch

```bash
$HOME/.cache/inkling-parity/venv/bin/python -m pip install -U \
  'git+https://github.com/ml-explore/mlx-lm.git@refs/pull/2086/head'
```

Run the text-only collector with a local MLX checkpoint

```bash
$HOME/.cache/inkling-parity/venv/bin/python \
  inkling_experiment/scripts/04_collect_router_stats_mlx.py \
  --model /path/to/mlx-community/Inkling-2-Mini-4bit \
  --data /tmp/inkling_calibration.jsonl \
  --out results/mlx-pilot/router_stats.json \
  --model-id mlx-community/Inkling-2-Mini-4bit \
  --revision <snapshot-revision> --limit 1
```

The collector does not generate text. It records router-selected indices, loop-pass counts, and routed activation energy. `05_score_expert_importance.py` and `compare_neutrino.py` consume its output unchanged.
### Pullback energy and repair

`scripts/pullback_energy.py` ports Cale's consumer-pullback-weighted neuron
score. It accepts Inkling's `(expert, channel, hidden)` gate, up, and down
weights and supports either ordinary L2, a diagonal metric, or a full PSD
metric. `scripts/cholesky_repair.py` provides the first-pass split-calibration
ridge repair. It selects the ridge on the held-out half, refits on all rows,
and reports `rel_raw`, `rel_chol`, and `val_gain`.

For a prepared layer archive, run:

```bash
python3 scripts/13_pullback_energy_repair.py layer.npz \
  --output results/pullback_layer0.json
```

The archive must contain `x_flat`, `idx_topk`, `routing_weight`, `gate`, `up`,
and `down`. Optional `pullback` is a `(hidden,)` diagonal or `(hidden,hidden)`
matrix. Optional `features` and `targets` enable the repair report. The full
metric is intended for small validation layers. A diagonal metric estimated by
`pullback_metric_from_targets` is the memory-safe Inkling default.

For a real MLX checkpoint, the bounded one-layer collector is:

```bash
PYTHONPATH=scripts python3 scripts/14_collect_pullback_energy_mlx.py \
  --model /path/to/mlx-inkling --data calibration.jsonl \
  --layer 0 --limit 1 --out results/mlx-pullback-layer0.json
```

It dequantizes only the selected layer, records actual router hidden states and
routes, computes the score, and emits a compact routing-weight Cholesky repair
report. That repair design is a first-pass prototype. The full channel-level
sparse-MoE solver remains a separate follow-up for production compression.

## Colab recovery fine-tuning

`notebooks/inkling_recovery_colab.ipynb` is a guarded Google Colab workflow for
CUDA/Transformers recovery fine-tuning. It checks GPU capacity, authenticates to
Hugging Face through Colab Secrets, performs a model-load smoke test, and then
runs the router-only driver in `scripts/23_colab_recovery_train.py`. The driver
caches teacher logits and releases the teacher before loading the student to
reduce peak GPU memory. Set the `STUDENT` path to a physical Torch/Transformers
90% checkpoint. The existing MLX checkpoint is inference-only and is rejected by
this workflow.
