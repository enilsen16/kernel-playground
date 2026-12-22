"""Replay the reference suite and isolate Qwen's normalization precision."""
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from .assets import BASE, ROOT, snapshot
from .reference import OUT
from .runtime import Memory, rms


class ReferenceNorm(nn.Module):
    """Transformers adds 1 to the raw weight in float32 before multiplying."""
    def __init__(self, old, raw):
        super().__init__()
        self.weight = raw.astype(mx.float32) + 1
        self.eps = old.eps

    def __call__(self, x):
        return mx.fast.rms_norm(x.astype(mx.float32), self.weight, self.eps).astype(x.dtype)


def change_norms(model):
    suffixes = ("input_layernorm.weight", "post_attention_layernorm.weight",
                "q_norm.weight", "k_norm.weight", "model.language_model.norm.weight")
    count = 0
    for file in snapshot(BASE).glob("*.safetensors"):
        for name, w in mx.load(str(file)).items():
            if not name.startswith("model.language_model.") or not name.endswith(suffixes):
                continue
            module = model.net
            *path, attr, _ = name.split(".")[2:]
            for part in path:
                module = module[int(part)] if part.isdigit() else getattr(module, part)
            setattr(module, attr, ReferenceNorm(getattr(module, attr), w))
            count += 1
    assert count == 81


def replay(model, store, row):
    ids = model.prompt_ids(row["question"])
    assert ids == row["ids"]
    cache = model.lm.make_cache()
    h = model.text(ids, cache)
    gate = model.linear(rms(h), "reader.gate").item()
    labels = "ABCD" if len(row["target"]) == 1 else None
    output = model._decode(h, cache, store, 12, labels, None)
    return dict(text=output["answer"], reads=output["reads"], gate=gate,
                scores=output.get("logits"))


def main():
    rows = list(map(json.loads, (OUT / "suite.jsonl").read_text().splitlines()))
    assert len(rows) == 30
    model = Memory()
    store = model.restore(ROOT / "capacity1/10.safetensors")
    for mode in ("mlx", "fp32_norm"):
        if mode == "fp32_norm":
            change_norms(model)
        for row in rows:
            row[mode] = replay(model, store, row)
        print(mode, sum(row[mode]["text"] == row["text"] for row in rows))
    with Path("results/fwem/validation-suite.jsonl").open("w") as f:
        for row in rows:
            del row["ids"]
            print(json.dumps(row), file=f)


if __name__ == "__main__":
    main()
