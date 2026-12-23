"""Joint FWEM writer-head and reader training on evicted BABILong cases."""
import argparse
import copy
import json
import random
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

from .assets import REVISIONS, ROOT
from .babilong import dataset, split
from .runtime import Memory, rms
from .train_reader import answer_loss, attention, init as init_reader, read_hidden

sys.path.insert(0, str(ROOT / "upstream"))
from fwem.eval import benchmarks
from fwem.eval.sample import Sample


def init_writer(dim, rank=8):
    return {
        "writer.head.0_a": mx.random.normal((dim, rank)) * dim ** -0.5,
        "writer.head.0_b": mx.zeros((rank, 10240)),
        "writer.head.2_a": mx.random.normal((10240, rank)) * 10240 ** -0.5,
        "writer.head.2_b": mx.zeros((rank, 5120)),
    }


def writer_linear(model, x, name, params):
    out = model.linear(x, name)
    return out + (x @ params[name + "_a"]) @ params[name + "_b"]


def writer_project(model, states, params):
    x = rms(states)
    x = nn.gelu(writer_linear(model, x, "writer.head.0", params))
    return writer_linear(model, x, "writer.head.2", params)


def base_store(model):
    from .initial import initial_weights
    return mx.array(initial_weights(model.n, model.dim)), mx.zeros((model.dim, model.n))


def make_cases(model):
    rows = list(map(json.loads, Path("results/fwem/babilong.jsonl").read_text().splitlines()))
    source = dataset()
    cases = []
    for row in rows:
        if not row["evicted"]:
            continue
        index = int(row["id"].rsplit("-", 1)[1])
        text = source[index]["input"].strip()
        prefix, tail = split(model.encode(text))
        sample = Sample(
            bench="babilong", id=row["id"], doc=row["id"], task="qa1",
            context=text, question=source[index]["question"].strip(),
            golds=[source[index]["target"]], meta={"bin": 16384},
        )
        query = benchmarks.prompt(sample, model.tok.decode(tail))[1]["content"]
        person = sample.question.split()[-1].rstrip("?")
        cases.append(dict(id=row["id"], prefix=prefix, query=query,
                          person=person, gold=source[index]["target"]))
    return cases


def prepare(model, case):
    store = base_store(model)
    hidden = []
    start = perf_counter()
    for offset in range(0, len(case["prefix"]), 4096):
        chunk = case["prefix"][offset:offset + 4096]
        tokens = model.neurons(store)
        state = model.write_states(chunk, tokens)
        mx.eval(state)
        hidden.append(state)
        delta = model.update(state)
        store = store[0] + delta[0], store[1] + delta[1]
        mx.eval(*store)
    cache = model.lm.make_cache()
    h = model.text(model.prompt_ids(case["query"]), cache)
    mx.eval(h, [layer.state for layer in cache])
    case = dict(case, hidden=hidden, context=(h, cache), prepare_seconds=perf_counter() - start)
    return case


def adapted_store(model, case, writer_params):
    store = base_store(model)
    for hidden in case["hidden"]:
        states = rms(hidden)
        for index in range(model.cfg["head_layers"]):
            states = model.mix(states, index)
        delta = writer_project(model, states, writer_params) / model.dim ** 0.5
        a, b = mx.split(delta, 2, axis=-1)
        store = store[0] + a, store[1] + b.T
    return store


def evaluate(model, cases, reader_params, writer_params):
    model.reader_adapter = reader_params
    correct = 0
    rows = []
    for case in cases:
        store = adapted_store(model, case, writer_params)
        result = model._decode(case["context"][0], copy.deepcopy(case["context"][1]),
                               store, 20, None, None)
        hit = case["gold"].lower() in result["answer"].lower()
        correct += hit
        rows.append(dict(id=case["id"], gold=case["gold"], correct=hit, **result))
    return dict(correct=correct, total=len(cases), rows=rows)


def run(out, epochs=1, train_limit=8, val_limit=8):
    out = Path(out)
    if out.exists():
        raise FileExistsError("Choose a new joint-training output directory")
    out.mkdir(parents=True)
    mx.random.seed(42)
    model = Memory()
    cases = make_cases(model)
    train_cases = cases[:train_limit]
    val_cases = cases[train_limit:train_limit + val_limit]
    started = perf_counter()
    train_cases = [prepare(model, case) for case in train_cases]
    val_cases = [prepare(model, case) for case in val_cases]
    prepare_seconds = perf_counter() - started
    print("prepared", len(train_cases), len(val_cases), round(prepare_seconds, 1), flush=True)

    reader_params = init_reader(model.dim)
    writer_params = init_writer(model.dim)
    params = dict(reader_params, **writer_params)
    optimizer = optim.Adam(learning_rate=0.0003)
    model.net.train()
    rng = random.Random(42)
    records = []
    for epoch in range(epochs):
        order = list(range(len(train_cases)))
        rng.shuffle(order)
        losses = []
        started = perf_counter()
        for index in order:
            case = train_cases[index]

            def objective(weights):
                writer = {key: weights[key] for key in writer_params}
                reader = {key: weights[key] for key in reader_params}
                store = adapted_store(model, case, writer)
                h, cache, gates = read_hidden(model, reader, store, case["context"])
                return answer_loss(model, h, cache, gates, case["person"], case["gold"])

            with patch("mlx_lm.models.qwen3_next.scaled_dot_product_attention", attention):
                value, grads = mx.value_and_grad(objective)(params)
            grads, norm = optim.clip_grad_norm(grads, 1.0)
            params = optimizer.apply_gradients(grads, params)
            mx.eval(value, params, optimizer.state, norm)
            if not mx.isfinite(value).item() or not mx.isfinite(norm).item():
                raise ValueError("Nonfinite loss or gradient")
            losses.append(value.item())
        reader = {key: params[key] for key in reader_params}
        writer = {key: params[key] for key in writer_params}
        score = evaluate(model, val_cases, reader, writer)
        record = dict(epoch=epoch + 1, loss=sum(losses) / len(losses),
                      validation=score, train_examples=len(losses),
                      seconds=perf_counter() - started,
                      prepare_seconds=prepare_seconds,
                      peak_bytes=mx.get_peak_memory())
        records.append(record)
        mx.save_safetensors(str(out / f"epoch-{epoch + 1}.safetensors"), params,
                            metadata=REVISIONS)
        with (out / "profile.jsonl").open("a") as handle:
            print(json.dumps(record), file=handle)
        print(json.dumps(record), flush=True)
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--train-limit", type=int, default=8)
    parser.add_argument("--val-limit", type=int, default=8)
    args = parser.parse_args(argv)
    print(json.dumps(run(args.out, args.epochs, args.train_limit, args.val_limit),
                     indent=2, default=str))


if __name__ == "__main__":
    main()
