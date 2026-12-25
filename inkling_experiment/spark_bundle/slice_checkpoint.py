#!/usr/bin/env python3
"""Build a physically pruned Inkling-2-Mini checkpoint by slicing the official release.

The official checkpoint stores every routed-expert tensor (NVFP4 layers 0-19, MXFP8
layers 20-23, their block scales and per-expert amax) and the router weight/bias with
the expert index on dimension 0. Every scale is per expert except the scalar
`*_outer_scale_denominator`, so slicing the packed bytes is exactly equivalent to
dequantizing and then dropping experts. The output keeps the release layout, which
Transformers >= 5.24 dequantizes on load.

Usage:
  python slice_checkpoint.py --source /path/to/Inkling-2-Mini --mask data/mask_frequency90.json \
      --out /path/to/inkling-mini-frequency90 [--verify]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ORIGINAL_EXPERTS = 128
EXPERT_KEY = re.compile(
    r"^model\.llm\.layers\.(\d+)\.mlp\."
    r"(experts\.w(?:13|2)_weight(?:_scale|_amax)?|gate\.(?:weight|bias))$"
)
SHARED_KEY = re.compile(r"^model\.llm\.layers\.\d+\.mlp\.experts\.w(?:13|2)_weight_outer_scale_denominator$")


def load_mask(path: Path, budget: str | None, method: str | None) -> tuple[dict[int, list[int]], dict]:
    data = json.loads(path.read_text())
    if "keep" in data:
        keep, meta = data["keep"], {k: v for k, v in data.items() if k != "keep"}
    else:  # experiment mask file: {"masks": {budget: {"methods": {method: {layer: [...]}}}}}
        if budget is None or method is None:
            raise SystemExit("--budget and --method are required for experiment mask files")
        keep, meta = data["masks"][budget]["methods"][method], {"budget": float(budget), "method": method}
    keep = {int(layer): sorted(int(e) for e in experts) for layer, experts in keep.items()}
    sizes = {len(v) for v in keep.values()}
    if len(sizes) != 1:
        raise SystemExit(f"every layer must keep the same number of experts, got {sorted(sizes)}")
    for layer, experts in keep.items():
        if len(set(experts)) != len(experts) or not all(0 <= e < ORIGINAL_EXPERTS for e in experts):
            raise SystemExit(f"layer {layer}: invalid expert ids")
    return keep, meta


def find_source(source: str, revision: str | None) -> Path:
    path = Path(source)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(source, revision=revision))


def slice_shard(path: Path, keep: dict[int, list[int]], seen_layers: set[int]) -> dict[str, torch.Tensor]:
    out = {}
    with safe_open(path, "pt") as handle:
        for key in handle.keys():
            tensor = handle.get_tensor(key)
            match = EXPERT_KEY.match(key)
            if match:
                layer = int(match.group(1))
                if tensor.shape[0] != ORIGINAL_EXPERTS:
                    raise SystemExit(f"{key}: expected {ORIGINAL_EXPERTS} experts on dim 0, got {tuple(tensor.shape)}")
                if layer not in keep:
                    raise SystemExit(f"mask has no entry for layer {layer}")
                tensor = tensor[torch.tensor(keep[layer], dtype=torch.long)].contiguous()
                seen_layers.add(layer)
            elif SHARED_KEY.match(key):
                if tensor.numel() != 1:
                    raise SystemExit(f"{key}: expected a scalar shared scale, got {tuple(tensor.shape)}")
            elif ".mlp." in key and key.startswith("model.llm.") and tensor.ndim and tensor.shape[0] == ORIGINAL_EXPERTS:
                raise SystemExit(f"unrecognised per-expert tensor {key} {tuple(tensor.shape)}; refusing to guess")
            out[key] = tensor
    return out


def verify(source: Path, out: Path, keep: dict[int, list[int]], layers=(0, 20)) -> dict:
    """Check slice-then-dequantize == dequantize-then-slice with Transformers' own decoder."""
    from transformers.core_model_loading import Inkling2LoopDequantizeExperts

    op = Inkling2LoopDequantizeExperts()
    results = {}

    def read(root: Path, names: list[str]) -> dict[str, torch.Tensor]:
        index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        tensors = {}
        for name in names:
            if name in index:
                with safe_open(root / index[name], "pt") as handle:
                    tensors[name] = handle.get_tensor(name)
        return tensors

    for layer in layers:
        idx = torch.tensor(keep[layer], dtype=torch.long)
        for proj in ("w13", "w2"):
            base = f"model.llm.layers.{layer}.mlp.experts.{proj}_weight"
            names = [base, base + "_scale", base + "_amax", base + "_outer_scale_denominator"]
            original, sliced = read(source, names), read(out, names)

            def decode(tensors):
                # MXFP8 layers have no amax/denominator; the op treats absent sources as None.
                return op.convert(tensors, names, ["w"])["w"]

            a = decode(original)[idx]
            b = decode(sliced)
            equal = bool(torch.equal(a, b))
            results[f"layer{layer}.{proj}"] = {"shape": list(b.shape), "exact_equal": equal,
                                               "format": "nvfp4" if base + "_amax" in original else "mxfp8"}
            if not equal:
                raise SystemExit(f"dequantization mismatch at layer {layer} {proj}")
        for name in ("weight", "bias"):
            key = f"model.llm.layers.{layer}.mlp.gate.{name}"
            a, b = read(source, [key])[key][idx], read(out, [key])[key]
            if not torch.equal(a, b):
                raise SystemExit(f"router mismatch at {key}")
            results[f"layer{layer}.gate.{name}"] = {"exact_equal": True}
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="thinkingmachines/Inkling-2-Mini", help="local dir or HF repo id")
    ap.add_argument("--revision", default="5703cc202c340ac1bfcaa761345d5fd4cfc1d21c",
                    help="HF revision (default: the release this bundle was tested against)")
    ap.add_argument("--mask", type=Path, required=True)
    ap.add_argument("--budget")
    ap.add_argument("--method")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--verify", action="store_true", help="also check against Transformers' dequantizer")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    started = time.time()
    keep, mask_meta = load_mask(args.mask, args.budget, args.method)
    retained = len(next(iter(keep.values())))
    source = find_source(args.source, args.revision)
    if args.out.exists() and any(args.out.iterdir()) and not args.force:
        raise SystemExit(f"{args.out} is not empty; pass --force to overwrite")
    args.out.mkdir(parents=True, exist_ok=True)

    index = json.loads((source / "model.safetensors.index.json").read_text())
    shards = sorted(set(index["weight_map"].values()))
    seen_layers: set[int] = set()
    total = 0
    for shard in shards:
        print(f"slicing {shard} ...", flush=True)
        tensors = slice_shard(source / shard, keep, seen_layers)
        total += sum(t.numel() * t.element_size() for t in tensors.values())
        save_file(tensors, str(args.out / shard), metadata={"format": "pt"})
        del tensors
    missing = sorted(set(keep) - seen_layers)
    if missing:
        raise SystemExit(f"mask layers never seen in checkpoint: {missing}")

    # Copy every non-weight file verbatim (tokenizer, chat template, quant config, mtp head, ...).
    for item in source.iterdir():
        if item.name in shards or item.name == "config.json" or item.name == "model.safetensors.index.json":
            continue
        if item.is_file():
            shutil.copyfile(item, args.out / item.name)  # not copy2: HF cache blobs are read-only
        elif item.is_dir():
            shutil.copytree(item, args.out / item.name, dirs_exist_ok=True, copy_function=shutil.copyfile)

    config = json.loads((source / "config.json").read_text())
    text = config.get("text_config", config)
    text["n_routed_experts"] = retained
    text["num_experts_per_tok"] = min(int(text["num_experts_per_tok"]), retained)
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    index.setdefault("metadata", {})["total_size"] = total
    (args.out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")

    manifest = {
        "status": "sliced",
        "layout": "official_release_modelopt",
        "source": str(args.source),
        "source_path": str(source),
        "revision": args.revision if not Path(args.source).is_dir() else None,
        "mask_file": args.mask.name,
        "mask_sha256": hashlib.sha256(args.mask.read_bytes()).hexdigest(),
        **mask_meta,
        "original_experts": ORIGINAL_EXPERTS,
        "retained_experts": retained,
        "layers": len(keep),
        "total_weight_bytes": total,
        "seconds": round(time.time() - started, 1),
    }
    if args.verify:
        print("verifying against transformers dequantizer ...", flush=True)
        manifest["verification"] = verify(source, args.out, keep)
    (args.out / "pruning_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "verification"}, indent=2))
    if args.verify:
        print("verification: all exact", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
