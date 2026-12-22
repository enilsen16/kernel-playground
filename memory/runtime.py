"""MLX inference adapted from sdkyuanpanda/FWEM (Apache-2.0)."""
import json

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load

from .assets import BASE, FWEM, REVISIONS, snapshot
from .initial import initial_weights

SYSTEM = "You are a helpful assistant."
PREFIX = f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n"


def rms(x):
    x = x.astype(mx.float32)
    return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-6)


class Adapted(nn.Module):
    def __init__(self, base, a, b, scale):
        super().__init__()
        if (b.shape[0], a.shape[1]) != base.weight.shape or a.shape[0] != b.shape[1]:
            raise ValueError("Incompatible LoRA projection")
        self.base, self.a, self.b, self.scale = base, a, b, scale

    def __call__(self, x):
        delta = (x.astype(mx.float32) @ self.a.T) @ self.b.T
        return (self.base(x) + self.scale * delta).astype(x.dtype)


class Memory:
    def __init__(self):
        cfg = json.loads((snapshot(FWEM) / "config.json").read_text())["model"]
        if cfg["revision"] != REVISIONS[BASE]:
            raise ValueError("Wrong Qwen revision")
        self.cfg = cfg
        model, self.tok = load(str(snapshot(BASE)))
        self.lm = model.language_model
        self.net = self.lm.model
        self.weights = mx.load(str(snapshot(FWEM) / "model.safetensors"))
        pairs = [key for key in self.weights if "/lora_A/" in key]
        if len(pairs) != 152 or not self.lm.args.tie_word_embeddings:
            raise ValueError("Expected the Qwen3.5-4B v1 checkpoint")
        for key in pairs:
            _, _, i, block, name, *_ = key.split("/")
            layer = getattr(self.net.layers[int(i)], block)
            a = self.weights.pop(key)
            b = self.weights.pop(key.replace("/lora_A/", "/lora_B/"))
            setattr(layer, name, Adapted(getattr(layer, name), a, b,
                                         cfg["lora_alpha"] / cfg["lora"]))
        emb = self.net.embed_tokens.weight
        self.dtype = emb.dtype
        self.dim = emb.shape[1]
        self.n = self.dim * cfg["expansion"]
        self.scale = mx.sqrt(mx.mean(mx.square(emb.astype(mx.float32)))).item()
        self.ends = {self.encode(t)[0] for t in ("<|im_end|>", "<|endoftext|>")}

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def linear(self, x, name):
        return x @ self.weights[name + ".weight"].T + self.weights.get(name + ".bias", 0)

    def forward(self, embeddings, cache):
        # Bound intermediate memory while retaining causal history.
        parts = []
        for i in range(0, len(embeddings), 512):
            x = embeddings[None, i:i + 512].astype(self.dtype)
            h = self.net(None, cache=cache, input_embeddings=x)[0]
            mx.eval(h)
            parts.append(h)
        return mx.concatenate(parts)

    def text(self, ids, cache):
        return self.forward(self.net.embed_tokens(mx.array(ids)), cache)[-1:]

    def mix(self, states, index):
        prefix = f"writer.layers.{index}."
        heads = self.cfg["layer_heads"]
        width = self.dim // heads
        y = rms(states)
        q, k, v = [self.linear(y, prefix + p).reshape(1, self.n, heads, width)
                   .transpose(0, 2, 1, 3) for p in ("q", "k", "v")]
        # All neurons attend to all others, including later positions.
        parts = []
        for i in range(0, self.n, 512):
            out = mx.fast.scaled_dot_product_attention(
                q[:, :, i:i + 512], k, v, scale=width ** -0.5)
            mx.eval(out)
            parts.append(out)
        mixed = mx.concatenate(parts, axis=2).transpose(0, 2, 1, 3).reshape(self.n, self.dim)
        states = states + self.linear(mixed, prefix + "out")
        y = rms(states)
        z = nn.silu(self.linear(y, prefix + "gate")) * self.linear(y, prefix + "up")
        return states + self.linear(z, prefix + "down")

    def project(self, x, name):
        return self.linear(nn.gelu(self.linear(rms(x), name + ".0")), name + ".2")

    def neurons(self, store):
        w1, w2 = store
        pair = mx.concatenate([w1, w2.T], axis=-1)
        return rms(self.project(pair, "writer.emb")) * self.scale

    def write_states(self, ids, tokens):
        cache = self.lm.make_cache()
        self.text(self.encode(PREFIX) + ids, cache)
        return self.forward(tokens, cache)

    def update(self, hidden):
        states = rms(hidden)
        for j in range(self.cfg["head_layers"]):
            states = self.mix(states, j)
        delta = self.project(states, "writer.head") / self.dim**0.5
        a, b = mx.split(delta, 2, axis=-1)
        return a, b.T

    def load_reader(self, path):
        weights, metadata = mx.load(str(path), return_metadata=True)
        if metadata != REVISIONS:
            raise ValueError("Incompatible reader checkpoint")
        shapes = {key + suffix: shape for key in ("query", "out")
                  for suffix, shape in (("_a", (self.dim, 8)), ("_b", (8, self.dim)))}
        if set(weights) != set(shapes) or any(
                w.shape != shapes[key] or w.dtype != mx.float32 or not mx.all(mx.isfinite(w)).item()
                for key, w in weights.items()):
            raise ValueError("Invalid reader weights")
        self.reader_adapter = weights

    def reader_linear(self, x, name, adapter):
        out = self.linear(x, "reader." + name)
        if adapter is not None:
            out = out + (x @ adapter[name + "_a"]) @ adapter[name + "_b"]
        return out

    def read(self, h, store, adapter=None):
        if adapter is None:
            adapter = getattr(self, "reader_adapter", None)
        w1, w2 = store
        x = self.reader_linear(rms(h), "query", adapter)
        y = x + nn.gelu(rms(x) @ w1.T) @ w2.T
        return rms(self.reader_linear(y, "out", adapter)) * self.scale

    def write(self, ids, store=None):
        if not ids:
            raise ValueError("Cannot write empty text")
        if store is None:
            w1 = mx.array(initial_weights(self.n, self.dim))
            store = w1, mx.zeros((self.dim, self.n))
        for i in range(0, len(ids), 4096):
            w1, w2 = store
            tokens = self.neurons(store)
            hidden = self.write_states(ids[i:i + 4096], tokens)
            a, b = self.update(hidden)
            store = w1 + a, w2 + b
            mx.eval(*store)
            self.validate(store)
        return store

    def validate(self, store):
        for x, shape in zip(store, [(self.n, self.dim), (self.dim, self.n)]):
            if x.shape != shape or x.dtype != mx.float32 or not mx.all(mx.isfinite(x)).item():
                raise ValueError("Invalid memory matrix")

    def save(self, path, store):
        mx.save_safetensors(str(path), dict(zip(("w1", "w2"), store)), metadata=REVISIONS)

    def restore(self, path):
        data, meta = mx.load(str(path), return_metadata=True)
        if meta != REVISIONS:
            raise ValueError("Memory checkpoint revision mismatch")
        store = data["w1"], data["w2"]
        self.validate(store)
        return store

    def ask(self, question, store=None, limit=48, *, choices=None, fixed_reads=None):
        if fixed_reads is not None and (store is None or choices is None or
                                        not 0 <= fixed_reads <= self.cfg["max_reads"]):
            raise ValueError("Fixed reads require a store, choices and a valid count")
        cache = self.lm.make_cache()
        h = self.text(self.prompt_ids(question), cache)
        return self._decode(h, cache, store, limit, choices, fixed_reads)

    def prompt_ids(self, question):
        prompt = self.tok.apply_chat_template(
            [dict(role="system", content=SYSTEM), dict(role="user", content=question)],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return self.encode(prompt)

    def _decode(self, h, cache, store, limit, choices, fixed_reads):
        output = []
        reads = row = 0
        while len(output) < limit:
            if (store is not None and row < self.cfg["max_reads"]
                    and reads < self.cfg["answer_reads"]
                    and (reads < fixed_reads if fixed_reads is not None
                         else self.linear(rms(h), "reader.gate").item() >= 0)):
                # A benchmark may defer the independent document write until first use.
                if callable(store):
                    store = store()
                h = self.forward(self.read(h, store), cache)
                row += 1
                reads += 1
            else:
                logits = self.net.embed_tokens.as_linear(h)
                if choices is not None:
                    # Constrain just the first text token after normal gated reads.
                    ids = [self.encode(label) for label in choices]
                    if not ids or any(len(x) != 1 for x in ids):
                        raise ValueError("Choices must be single tokens")
                    scores = logits[0, mx.array([x[0] for x in ids])].astype(mx.float32)
                    return dict(answer=choices[mx.argmax(scores).item()], reads=reads,
                                logits=scores.tolist())
                token = mx.argmax(logits).item()
                if token in self.ends:
                    break
                output.append(token)
                row = 0
                h = self.text([token], cache)
        return dict(answer=self.tok.decode(output), reads=reads, tokens=len(output),
                    truncated=len(output) == limit)
