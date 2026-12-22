"""Compare production MLX inference with reference.py fixtures on the same Mac."""
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from .assets import ROOT
from .capacity import document, facts
from .initial import initial_weights
from .reference import OUT, cases
from .runtime import Memory, PREFIX, rms


def diff(x, y):
    x = x.astype(mx.float32)
    y = y.astype(mx.float32)
    if x.shape != y.shape:
        raise ValueError((x.shape, y.shape))
    xx, yy = mx.sum(x*x), mx.sum(y*y)
    return dict(cosine=(mx.sum(x*y) / mx.sqrt(xx*yy)).item(),
                relative_l2=mx.sqrt(mx.sum(mx.square(x-y))/yy).item(),
                max_abs=mx.max(mx.abs(x-y)).item())


class Trace(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer
        self.is_linear = layer.is_linear

    def __call__(self, *args, **kwargs):
        self.output = self.layer(*args, **kwargs)
        return self.output


def fixture(name):
    return mx.load(str(OUT / (name + ".safetensors")))


def main():
    params = json.loads((OUT / "params.json").read_text())
    model = Memory()
    doc = model.encode(document(facts()[:10]))
    assert doc == params["doc"] and model.encode(PREFIX) == params["given"]
    shared = model.restore(ROOT / "capacity1/10.safetensors")
    init = fixture("init")
    w = mx.array(initial_weights(model.n, model.dim))
    blank = w, mx.zeros_like(w.T)
    tokens = model.neurons(blank)
    report = dict(scale=[model.scale, params["scale"]], w1=diff(w, init["w1"]),
                  neurons=diff(tokens, init["tokens"]))
    for name, q in cases().items():
        ref = fixture(name)
        ids = model.prompt_ids(q)
        assert ids == params[name]["ids"]
        layers = model.net.layers
        traced = [Trace(layer) for layer in layers]
        model.net.layers = traced
        h = model.text(ids, model.lm.make_cache())
        model.net.layers = layers
        rh = ref["hidden"][None].astype(model.dtype)
        logits = model.net.embed_tokens.as_linear(h)[0]
        gate = lambda state: model.linear(rms(state), "reader.gate").item()
        result = dict(layers=[diff(layer.output[0], ref[str(i)]) for i, layer in enumerate(traced)],
                      hidden=diff(h, rh), logits=diff(logits, ref["logits"]),
                      gate=[gate(h), ref["gate"].item()], gate_same_input=gate(rh),
                      reader_same_input=diff(model.read(rh, shared)[0], ref["token"]),
                      reader=diff(model.read(h, shared)[0], ref["token"]),
                      mlx_shared=model.ask(q, shared, limit=12), torch_shared=params[name]["shared"],
                      torch_own=params[name]["own"])
        report[name] = result
        print(name, result["hidden"], result["gate"], result["mlx_shared"])
    states = model.write_states(doc, tokens)
    original = fixture("states")["hidden"]
    report["write_states"] = diff(states, original)
    update = fixture("update")
    own = model.update(states)
    isolated = model.update(original)
    for i, key in enumerate(("dw1", "dw2")):
        report[key] = diff(own[i], update[key])
        report[key + "_same_input"] = diff(isolated[i], update[key])
        report[key + "_replay"] = diff(blank[i] + own[i], shared[i])
    for name, q in cases().items():
        store = init["w1"] + update["dw1"], update["dw2"]
        report[name]["mlx_torch_store"] = model.ask(q, store, limit=12)
    path = Path("results/fwem/validation.json")
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["write_states"], report["dw2"], report["dw2_same_input"])


if __name__ == "__main__":
    main()
