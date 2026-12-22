"""Train only low-rank FWEM reader updates by backpropagating through frozen Qwen."""
import argparse
import copy
import json
import math
import random
import sys
from time import perf_counter
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

from .assets import ROOT, REVISIONS
from .reader_data import TRAIN, PEOPLE, stories
from .runtime import Memory, rms

sys.path.insert(0, str(ROOT / "upstream"))
from fwem.eval import benchmarks
from fwem.eval.sample import Sample


def story_question(person, room):
    sample = Sample("babilong", "synthetic", "synthetic", "", f"Where is {person}?",
                    [room], task="qa1")
    return benchmarks.prompt(sample, "")[1]["content"]


def init(dim, rank=8):
    params = {}
    for key in ("query", "out"):
        params[key + "_a"] = mx.random.normal((dim, rank)) * (dim ** -0.5)
        params[key + "_b"] = mx.zeros((rank, dim))
    return params


def prefill(model, person):
    cache = model.lm.make_cache()
    ids = model.prompt_ids(story_question(person, ""))
    h = model.text(ids, cache)
    mx.eval(h, [layer.state for layer in cache])
    return h, cache


def attention(q, k, v, cache, scale, mask):
    # The fused single-token inference path lacks a backward pass on M1.
    repeats = q.shape[1] // k.shape[1]
    scores = (q * scale) @ mx.repeat(k, repeats, axis=1).swapaxes(-1, -2)
    if isinstance(mask, str):
        assert mask == "causal"
        length, total = scores.shape[-2:]
        mask = mx.arange(total)[None, :] <= mx.arange(total - length, total)[:, None]
    if mask is not None:
        scores = mx.where(mask, scores, -mx.inf) if mask.dtype == mx.bool_ else scores + mask
    return mx.softmax(scores, axis=-1, precise=True) @ mx.repeat(v, repeats, axis=1)


def read_hidden(model, params, store, context):
    # Teacher-force four latent reads and return the last hidden state.
    h, original = context
    cache = copy.deepcopy(original)
    gates = []
    for _ in range(4):
        token = model.read(h, store, params).astype(model.dtype)
        h = model.net(None, cache=cache, input_embeddings=token[None])[0]
        gates.append(model.linear(rms(h), "reader.gate"))
    return h, cache, gates


def answer_loss(model, h, cache, gates, person, room):
    prefix = f"The most recent location of {person} is"
    ids = model.encode(prefix + " " + room + ".<|im_end|>")
    index = len(model.encode(prefix))
    states = model.net(mx.array([ids[:-1]]), cache=cache)[0]
    logits = model.net.embed_tokens.as_linear(mx.concatenate([h, states]))
    ce = nn.losses.cross_entropy(logits.astype(mx.float32), mx.array(ids))
    gate = mx.concatenate(gates).flatten()
    gate_loss = nn.softplus(gate * mx.array([-1., -1., -1., 1.])).mean()
    return ce[index:-2].mean() + 0.2 * ce.mean() + 0.2 * gate_loss


def loss(model, params, store, context, person, room):
    h, cache, gates = read_hidden(model, params, store, context)
    return answer_loss(model, h, cache, gates, person, room)


def contrastive_loss(h_pos, h_neg, temperature=0.1):
    # InfoNCE between the same question read from two different-room stores.
    a = h_pos.reshape(-1)
    b = h_neg.reshape(-1)
    a = a / mx.linalg.norm(a)
    b = b / mx.linalg.norm(b)
    cos = (a * b).sum()
    scores = mx.stack([mx.stack([mx.array(1.0), cos]),
                       mx.stack([cos, mx.array(1.0)])]) / temperature
    return nn.losses.cross_entropy(scores, mx.array([0, 1])).mean()


def examples(data, split):
    return [(i, p, r) for i, row in enumerate(data) if row["split"] == split
            for p, r in row["targets"].items()]


def train(smoke=False, epochs=3, contrastive=False, contrastive_weight=1.0,
          temperature=0.1):
    if contrastive:
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Contrastive temperature must be positive and finite")
        if not math.isfinite(contrastive_weight) or contrastive_weight < 0:
            raise ValueError("Contrastive weight must be nonnegative and finite")
    if not smoke and (TRAIN / "loss.jsonl").exists():
        raise FileExistsError("Keep existing training results separate before rerunning")
    mx.random.seed(42)
    rng = random.Random(42)
    data = list(stories())
    assert json.loads((TRAIN / "stories.json").read_text()) == data
    m = Memory()
    params = init(m.dim)
    contexts = {p: prefill(m, p) for p in PEOPLE}
    print("gate", [m.linear(rms(h), "reader.gate").item() for h, _ in contexts.values()])
    # Use the differentiable MLX recurrence instead of the inference-only Metal kernel.
    m.net.train()
    opt = optim.Adam(learning_rate=0.0003)
    batch = examples(data, "train")
    by_person = {p: [x for x in batch if x[1] == p] for p in PEOPLE}
    for epoch in range(epochs):
        if not smoke:
            rng.shuffle(batch)
        losses = []
        start = perf_counter()
        for i, p, r in batch:
            state = m.restore(TRAIN / f"{i}.safetensors")
            if contrastive:
                choices = [x for x in by_person[p] if x[2] != r]
                j, _, negative_room = rng.choice(choices)
                negative_state = m.restore(TRAIN / f"{j}.safetensors")
            def objective(weights):
                h, cache, gates = read_hidden(m, weights, state, contexts[p])
                total = answer_loss(m, h, cache, gates, p, r)
                if contrastive:
                    nh, ncache, ngates = read_hidden(
                        m, weights, negative_state, contexts[p])
                    ntotal = answer_loss(m, nh, ncache, ngates, p, negative_room)
                    total = 0.5 * (total + ntotal) + contrastive_weight * \
                        contrastive_loss(h, nh, temperature)
                return total
            with patch("mlx_lm.models.qwen3_next.scaled_dot_product_attention", attention):
                value, grads = mx.value_and_grad(objective)(params)
            grads, norm = optim.clip_grad_norm(grads, 1.0)
            params = opt.apply_gradients(grads, params)
            mx.eval(value, params, opt.state, norm)
            if not mx.isfinite(norm).item() or not mx.isfinite(value).item():
                raise ValueError("Nonfinite loss or gradient")
            losses.append(value.item())
            if len(losses) % 12 == 0 or smoke:
                print(epoch, len(losses), sum(losses)/len(losses), norm.item(),
                      round(perf_counter()-start, 1), mx.get_peak_memory())
            if smoke and len(losses) == 2:
                return
        mx.save_safetensors(str(TRAIN / f"epoch-{epoch+1}.safetensors"), params, metadata=REVISIONS)
        with (TRAIN / "loss.jsonl").open("a") as f:
            print(json.dumps(dict(epoch=epoch+1, losses=losses)), file=f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--contrastive", action="store_true")
    parser.add_argument("--contrastive-weight", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=0.1)
    train(**vars(parser.parse_args()))
