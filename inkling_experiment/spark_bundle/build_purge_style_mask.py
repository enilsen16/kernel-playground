#!/usr/bin/env python3
"""Build a PURGE-style reconstruction mask for Inkling-2-Mini.

This is a small, runnable Stage-1 approximation of PURGE.  It captures the dense
expert outputs on a calibration sample, scores candidate deletions under the
model's native top-k rerouting and gate renormalization, and greedily removes
experts with the smallest weighted reconstruction increase.  It uses a fixed
random projection for the greedy search to keep the Spark memory bounded.

The paper's full convex relaxation and swap refinement are not reproduced here.
The output is deliberately marked ``purge_style_stage1`` so it is not confused
with an official PURGE implementation.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import recovery


LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp$")


def find_mlp_layers(model):
    found = {}
    for name, module in model.named_modules():
        m = LAYER_RE.search(name)
        if m and hasattr(module, "experts") and hasattr(module, "gate"):
            found[int(m.group(1))] = module
    if not found:
        raise SystemExit("could not find Inkling MLP layers with experts and gate modules")
    return dict(sorted(found.items()))


def project_matrix(hidden: int, dim: int, seed: int, device: torch.device) -> torch.Tensor:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return torch.randn(hidden, dim, generator=generator, device=device, dtype=torch.float32) / (dim ** 0.5)


def expert_outputs(experts, hidden_states: torch.Tensor, projection: torch.Tensor) -> torch.Tensor:
    """Return projected output for every expert, one expert at a time."""
    values = []
    with torch.no_grad():
        for expert in range(int(experts.num_experts)):
            gate_up = F.linear(hidden_states, experts.gate_up_proj[expert])
            activated = experts._apply_gate(gate_up)
            output = F.linear(activated, experts.down_proj[expert])
            values.append(output.float().matmul(projection))
    return torch.stack(values, dim=1)


def rerouted_prediction(projected: torch.Tensor, logits: torch.Tensor, gate, keep: list[int], top_k: int) -> torch.Tensor:
    scores = gate.score_fn(logits.float())
    bias = gate.e_score_correction_bias.float()
    ids = torch.tensor(keep, device=logits.device)
    ranking = (scores[:, ids] + bias[ids]).topk(top_k, dim=-1).indices
    chosen = ids[ranking]
    weights = scores.gather(1, chosen)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    selected = projected.gather(1, chosen[..., None].expand(-1, -1, projected.shape[-1]))
    return (selected * weights[..., None]).sum(dim=1) * float(gate.routed_scaling_factor)


def weighted_error(projected: torch.Tensor, logits: torch.Tensor, original: torch.Tensor,
                   gate, keep: list[int], top_k: int, weights: torch.Tensor) -> float:
    pred = rerouted_prediction(projected, logits, gate, keep, top_k)
    err = (pred - original).pow(2).mean(dim=-1)
    return float((err * weights).sum() / weights.sum().clamp_min(1e-8))


def collect(model, tokenizer, rows, device, max_length, tokens_per_layer, projection_dim, seed):
    """Record (router input, router logits, dense MoE output, token weight) for a random sample of
    tokens at every MoE layer. Looped layers run several times per forward; every pass is eligible."""
    layers = find_mlp_layers(model)
    pending = {}
    records = {layer: [] for layer in layers}
    handles = []
    current_weights = None
    per_call = max(1, -(-tokens_per_layer // max(1, len(rows))))  # ceil; the surplus is subsampled below
    picker = torch.Generator(device="cpu")
    picker.manual_seed(seed)

    def gate_hook(module, args, output, layer):
        pending[layer] = output[0].detach()  # router logits (fp32)

    def mlp_hook(module, args, output, layer):
        if layer not in pending:
            return
        logits = pending.pop(layer)
        hidden = args[0].detach().reshape(-1, args[0].shape[-1])
        original = output.detach().reshape(-1, output.shape[-1])
        weights = current_weights
        if weights is None or weights.numel() != hidden.shape[0]:
            weights = torch.ones(hidden.shape[0], device=hidden.device)
        if hidden.shape[0] > per_call:
            # Uniform random positions: the prompt prefix is the same boilerplate in every row.
            indices = torch.randperm(hidden.shape[0], generator=picker)[:per_call].to(hidden.device)
            hidden, logits, original, weights = hidden[indices], logits[indices], original[indices], weights[indices]
        records[layer].append((hidden, logits, original, weights))

    for layer, mlp in layers.items():
        handles.append(mlp.gate.register_forward_hook(lambda m, a, o, layer=layer: gate_hook(m, a, o, layer)))
        handles.append(mlp.register_forward_hook(lambda m, a, o, layer=layer: mlp_hook(m, a, o, layer)))

    try:
        for index, row in enumerate(rows):
            ids, start, _ = recovery.encode(tokenizer, row, max_length)
            x = torch.tensor([ids], device=device)
            # Give answer/reasoning tokens more weight, following PURGE's functional weighting idea.
            current_weights = torch.ones(len(ids), device=device)
            current_weights[:start] = 0.5
            current_weights[start:] = 1.5
            if (index + 1) % 16 == 0 or index + 1 == len(rows):
                recovery.log(f"  calibration {index + 1}/{len(rows)}")
            with torch.no_grad():
                recovery.logits_for(model, x)
    finally:
        for handle in handles:
            handle.remove()

    out = {}
    for layer, layer_records in records.items():
        if not layer_records:
            raise SystemExit(f"layer {layer} produced no calibration records")
        hidden = torch.cat([r[0] for r in layer_records], dim=0)
        logits = torch.cat([r[1] for r in layer_records], dim=0).float()
        original = torch.cat([r[2] for r in layer_records], dim=0)
        weights = torch.cat([r[3] for r in layer_records], dim=0).float()
        if hidden.shape[0] > tokens_per_layer:  # looped layers collect one sample per pass
            keep = torch.randperm(hidden.shape[0], generator=picker)[:tokens_per_layer].to(hidden.device)
            hidden, logits, original, weights = hidden[keep], logits[keep], original[keep], weights[keep]
        projection = project_matrix(hidden.shape[-1], projection_dim, seed + layer, device)
        out[layer] = (hidden, logits, original.float().matmul(projection), weights, projection)
    return layers, out


def build_mask(layers, samples, keep_count: int, top_k: int) -> dict[int, list[int]]:
    result = {}
    for layer, mlp in layers.items():
        hidden, logits, original, weights, projection = samples[layer]
        projected = expert_outputs(mlp.experts, hidden, projection)
        experts = projected.shape[1]
        keep = list(range(experts))
        baseline = weighted_error(projected, logits, original, mlp.gate, keep, top_k, weights)
        scale = float((original.pow(2).mean(dim=-1) * weights).sum() / weights.sum().clamp_min(1e-8))
        if baseline > 1e-2 * scale:
            raise SystemExit(f"layer {layer}: all-expert reconstruction error {baseline:.3g} vs output power "
                             f"{scale:.3g}; the rerouting replica does not match the model")
        while len(keep) > keep_count:
            best, best_error = None, None
            # Evaluate every deletion. This is practical at Mini's 128 experts and
            # keeps the objective faithful to native rerouting and renormalization.
            for expert in keep:
                candidate = [x for x in keep if x != expert]
                error = weighted_error(projected, logits, original, mlp.gate, candidate, top_k, weights)
                if best_error is None or error < best_error:
                    best, best_error = expert, error
            keep.remove(best)
            baseline = best_error
        result[layer] = sorted(keep)
        print(json.dumps({"layer": layer, "kept": len(keep), "tokens": int(hidden.shape[0]),
                          "reconstruction_error": baseline, "relative_error": baseline / max(scale, 1e-12)}),
              flush=True)
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--revision", default="5703cc202c340ac1bfcaa761345d5fd4cfc1d21c")
    ap.add_argument("--calibration", type=Path, action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--keep", type=float, default=0.9)
    ap.add_argument("--max-rows", type=int, default=64)
    ap.add_argument("--tokens-per-layer", type=int, default=8192)
    ap.add_argument("--projection-dim", type=int, default=128)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    if not 0 < args.keep <= 1:
        raise SystemExit("--keep must be in (0, 1]")
    device = recovery.pick_device(args.device)
    rows = recovery.read_rows(args.calibration, args.max_rows)
    tokenizer = recovery.load_tokenizer(args.source)
    model, report = recovery.load_model(args.source, device)
    model.eval()
    layers = find_mlp_layers(model)
    experts = next(iter(layers.values())).experts.num_experts
    keep_count = max(int(model.config.get_text_config().num_experts_per_tok), round(experts * args.keep))
    if keep_count >= experts:
        raise SystemExit("--keep does not remove any experts")
    started = time.time()
    found, samples = collect(model, tokenizer, rows, device, args.max_length,
                             args.tokens_per_layer, args.projection_dim, args.seed)
    masks = build_mask(found, samples, keep_count, int(model.config.get_text_config().num_experts_per_tok))
    payload = {
        "budget": args.keep,
        "method": "purge_style_stage1",
        "source": "dense reconstruction with native rerouting and functional token weights",
        "paper": "https://arxiv.org/abs/2612.50731",
        "model": args.source,
        "revision": args.revision,
        "calibration_rows": len(rows),
        "tokens_per_layer": args.tokens_per_layer,
        "projection_dim": args.projection_dim,
        "kept_experts": keep_count,
        "seconds": round(time.time() - started, 1),
        "keep": {str(layer): values for layer, values in masks.items()},
        "load_report": report,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"out": str(args.out), "layers": len(masks), "kept": keep_count,
                      "seconds": payload["seconds"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
