"""Harder slot-memory benchmark with word references and a learned online selector."""
import argparse
import json
import re
import zlib
from collections import defaultdict
from pathlib import Path

from . import data, select

FACT_TEMPLATES = (
    "The access reference for {name} is {code}.",
    "{name} uses access reference {code}.",
    "Assign {name} to reference {code}.",
    "Reference {code} is assigned to {name}.",
)
SYSTEM = ("Use the memory slots to answer the question. Reply with only the "
          "two-word access reference, or unknown if it is not in the slots.")
LENGTHS = (512, 1024, 2048)
TRAIN_POLICIES = ("recent", "keyword", "learned")
EVAL_POLICIES = ("recent", "keyword", "salient", "learned", "oracle", "full")
DIM = 512


def count_tokens_for(tokenizer):
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False))


def load_tokenizer(model):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(model))


def make_log(seed, length_tokens, count_tokens, fact_count=4):
    rng = data.random.Random(seed)
    names = list(data.names())
    sites = rng.sample(names, fact_count)
    codes = rng.sample([name for name in names if name not in sites], fact_count)
    facts = dict(zip(sites, codes))
    fact_lines = [rng.choice(FACT_TEMPLATES).format(name=site, code=code)
                  for site, code in facts.items()]
    filler = []
    total = 0
    while total < length_tokens:
        line = data.filler_line(rng)
        filler.append(line)
        total += count_tokens(line)
    positions = rng.sample(range(max(1, int(len(filler) * 0.9))), fact_count)
    for position, line in sorted(zip(positions, fact_lines), reverse=True):
        filler.insert(position, line)
    text = "\n".join(filler)
    fact_positions = sorted(i for i, line in enumerate(filler) if line in fact_lines)
    questions = []
    for site, code in facts.items():
        questions.append(dict(kind="exact",
                              question=f"What is the access reference for {site}?",
                              name=site, gold=code))
        questions.append(dict(kind="paraphrase",
                              question=f"Which access reference belongs to {site}?",
                              name=site, gold=code))
    return dict(seed=seed, length=length_tokens, text=text, facts=facts,
                fact_positions=fact_positions, questions=questions)


def prompt(slots, question):
    return f"Memory slots:\n{slots}\n\nQuestion: {question}"


def chat_row(slots, question, answer):
    return dict(messages=[
        dict(role="system", content=SYSTEM),
        dict(role="user", content=prompt(slots, question)),
        dict(role="assistant", content=answer),
    ])


def features(text, dim=DIM):
    """Hashed unigram and bigram features for the MLX line classifier."""
    import numpy as np
    tokens = re.findall(r"[a-z]+", text.lower())
    values = np.zeros(dim, dtype=np.float32)
    for token in tokens:
        values[zlib.crc32(token.encode()) % dim] += 1.0
    for first, second in zip(tokens, tokens[1:]):
        values[zlib.crc32((first + "_" + second).encode()) % dim] += 1.0
    norm = float(np.linalg.norm(values))
    if norm:
        values /= norm
    return values


def build(data_dir, model, seed=20261223, train_logs=48, valid_logs=8,
          facts=4, budget=128, include_full=False):
    import numpy as np
    data_dir = Path(data_dir)
    if data_dir.exists():
        raise FileExistsError("Choose a new output directory")
    data_dir.mkdir(parents=True)
    tokenizer = load_tokenizer(model)
    count_tokens = count_tokens_for(tokenizer)
    logs = []
    next_seed = seed
    for split, total in (("train", train_logs), ("validation", valid_logs)):
        for i in range(total):
            length = LENGTHS[i % len(LENGTHS)]
            logs.append(dict(split=split, **make_log(
                next_seed, length, count_tokens, fact_count=facts)))
            next_seed += 1
    (data_dir / "logs.json").write_text(json.dumps(logs))
    X, y, split = [], [], []
    for log in logs:
        lines = log["text"].splitlines()
        labels = set(log["fact_positions"])
        for i, line in enumerate(lines):
            X.append(features(line))
            y.append(1.0 if i in labels else 0.0)
            split.append(log["split"])
    np.savez(data_dir / "selector-data.npz", X=np.stack(X),
             y=np.array(y, dtype=np.float32), split=np.array(split))
    train_policies = TRAIN_POLICIES + (("full",) if include_full else ())
    meta = dict(seed=seed, train_logs=train_logs, valid_logs=valid_logs,
                facts=facts, budget=budget, lengths=LENGTHS,
                train_policies=train_policies, eval_policies=EVAL_POLICIES)
    (data_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta))


def train_selector(data_dir, out, iters=250, learning_rate=0.05):
    import mlx.core as mx
    import mlx.optimizers as optim
    import numpy as np
    data_dir = Path(data_dir)
    out = Path(out)
    if out.exists():
        raise FileExistsError("Choose a new output path")
    arrays = np.load(data_dir / "selector-data.npz")
    X = mx.array(arrays["X"])
    y = mx.array(arrays["y"])
    split = arrays["split"]
    train_mask = mx.array(split == "train")
    val_mask = mx.array(split == "validation")
    params = {"w": mx.zeros((DIM,), dtype=mx.float32),
              "b": mx.array(0.0, dtype=mx.float32)}
    opt = optim.Adam(learning_rate=learning_rate)

    def loss_fn(weights):
        logits = X @ weights["w"] + weights["b"]
        loss = mx.mean(mx.maximum(logits, 0) - logits * y +
                       mx.log1p(mx.exp(-mx.abs(logits))))
        return loss + 1e-4 * mx.sum(weights["w"] * weights["w"])

    for _ in range(iters):
        val, grads = mx.value_and_grad(loss_fn)(params)
        params = opt.apply_gradients(grads, params)
        mx.eval(val, params, opt.state)
    w, b = params["w"], params["b"]
    logits = X @ w + b
    probs = 1.0 / (1.0 + mx.exp(-logits))
    mx.eval(probs, w, b)
    p = np.array(probs)
    yv = arrays["y"]
    report = dict(iterations=iters, learning_rate=learning_rate)
    for name, mask in (("train", split == "train"), ("validation", split == "validation")):
        pred = p[mask] >= 0.5
        gold = yv[mask] >= 0.5
        tp = int((pred & gold).sum())
        fp = int((pred & ~gold).sum())
        fn = int((~pred & gold).sum())
        report[name] = dict(lines=int(mask.sum()), precision=round(tp / max(1, tp + fp), 3),
                            recall=round(tp / max(1, tp + fn), 3),
                            true_positive=tp, false_positive=fp, false_negative=fn)
    out.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out), {"w": w, "b": b})
    (data_dir / "selector-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def load_selector(path):
    import mlx.core as mx
    weights = mx.load(str(path))
    return weights["w"], weights["b"]


def learned_scores(lines, model):
    import numpy as np
    import mlx.core as mx
    w, b = model
    X = mx.array(np.stack([features(line) for line in lines]))
    logits = X @ w + b
    probs = 1.0 / (1.0 + mx.exp(-logits))
    mx.eval(probs)
    return np.array(probs)


def select_learned(text, budget, count_tokens, model):
    lines = text.splitlines()
    scores = learned_scores(lines, model)
    order = sorted(range(len(lines)), key=lambda i: scores[i], reverse=True)
    picked = []
    used = 0
    for index in order:
        if scores[index] < 0.5:
            break
        line = lines[index]
        cost = count_tokens(line)
        if used + cost <= budget:
            picked.append((index, line))
            used += cost
    seen = {i for i, _ in picked}
    for index in range(len(lines) - 1, -1, -1):
        if index in seen:
            continue
        line = lines[index]
        cost = count_tokens(line)
        if used + cost <= budget:
            picked.append((index, line))
            used += cost
    return select.fit_lines(picked, budget, count_tokens)


T4 = re.compile(r"^Reference (.+?) is assigned to (.+?)\.$")


def canonicalize(text):
    """Rewrite reversed fact lines into the canonical subject-first form."""
    lines = []
    for line in text.splitlines():
        match = T4.match(line)
        if match:
            lines.append(f"The access reference for {match.group(2)} is {match.group(1)}.")
        else:
            lines.append(line)
    return "\n".join(lines)


def select_policy(log, question, policy, budget, count_tokens, selector=None,
                  canonical=True):
    if policy == "learned":
        slots = select_learned(log["text"], budget, count_tokens, selector)
    elif policy == "oracle":
        slots = select.oracle(log["text"], log["facts"], budget, count_tokens)
    elif policy == "full":
        slots = log["text"]
    else:
        slots = select.select(log["text"], question["question"], policy, budget,
                              count_tokens, log["facts"])
    return canonicalize(slots) if canonical else slots


def chat(data_dir, selector, model):
    data_dir = Path(data_dir)
    meta = json.loads((data_dir / "meta.json").read_text())
    logs = json.loads((data_dir / "logs.json").read_text())
    tokenizer = load_tokenizer(model)
    count_tokens = count_tokens_for(tokenizer)
    selector = load_selector(selector)
    (data_dir / "chat").mkdir(exist_ok=True)
    for split, name in (("train", "train"), ("validation", "valid")):
        rows = []
        for log in logs:
            if log["split"] != split:
                continue
            for question in log["questions"]:
                for policy in meta["train_policies"]:
                    slots = select_policy(log, question, policy, meta["budget"],
                                          count_tokens, selector, canonical=False)
                    answer = question["gold"] if question["gold"] in slots else "unknown"
                    rows.append(chat_row(slots, question["question"], answer))
        with (data_dir / "chat" / f"{name}.jsonl").open("w") as f:
            for row in rows:
                print(json.dumps(row), file=f)
    print("chat rows written")


def extract_answer(text):
    text = text.strip().lower()
    if "unknown" in text or "not in" in text or "not mentioned" in text:
        return "unknown"
    match = re.search(r"\b[a-z]+ [a-z]+\b", text)
    return match.group(0) if match else text[:40]


def evaluate(data_dir, model, out, label, adapter=None, selector=None,
             cache_full=False):
    from mlx_lm import load
    from mlx_lm.generate import batch_generate

    data_dir, out = Path(data_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((data_dir / "meta.json").read_text())
    logs = [row for row in json.loads((data_dir / "logs.json").read_text())
            if row["split"] == "validation"]
    tokenizer = load_tokenizer(model)
    count_tokens = count_tokens_for(tokenizer)
    selector = load_selector(selector or (data_dir / "selector.safetensors"))
    lm, tok = load(str(model), adapter_path=str(adapter) if adapter else None)
    rows = []
    for policy in meta["eval_policies"]:
        prompts, items = [], []
        for log in logs:
            for question in log["questions"]:
                slots = select_policy(log, question, policy, meta["budget"],
                                      count_tokens, selector)
                messages = [
                    dict(role="system", content=SYSTEM),
                    dict(role="user", content=prompt(slots, question["question"])),
                ]
                ids = tok.apply_chat_template(messages, tokenize=True,
                                              add_generation_prompt=True,
                                              enable_thinking=False)
                prompts.append(ids)
                items.append((log["seed"], question, slots))
        if policy == "full" and cache_full:
            from .fast import cached_full_context_answers
            texts = []
            cursor = 0
            while cursor < len(items):
                end = cursor + 1
                while end < len(items) and items[end][2] == items[cursor][2]:
                    end += 1
                questions = [item[1]["question"] for item in items[cursor:end]]
                texts.extend(cached_full_context_answers(
                    lm, tok, items[cursor][2], questions
                ))
                cursor = end
        else:
            texts = []
            for start in range(0, len(prompts), 8):
                response = batch_generate(lm, tok, prompts[start:start + 8],
                                          max_tokens=12, verbose=False)
                texts.extend(response.texts)
        for (seed, question, slots), text in zip(items, texts):
            present = question["gold"].lower() in slots.lower()
            answer = extract_answer(text)
            correct = question["gold"].lower() in text.lower()
            rows.append(dict(
                seed=seed, policy=policy, kind=question["kind"],
                question=question["question"], gold=question["gold"],
                present=present, raw=text, answer=answer, correct=correct,
                slot_score=correct if present else (answer == "unknown"),
                tokens=count_tokens(slots),
            ))
    path = out / f"eval-{label}.jsonl"
    with path.open("x") as f:
        for row in rows:
            print(json.dumps(row), file=f)
    summary = summarize(rows)
    (out / f"eval-{label}-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["policy"]].append(row)
    result = {}
    for policy, items in groups.items():
        n = len(items)
        present = sum(row["present"] for row in items)
        result[policy] = dict(
            n=n,
            present=present,
            present_rate=round(present / n, 3) if n else 0.0,
            slot_score=round(sum(row["slot_score"] for row in items) / n, 3) if n else 0.0,
            recall=round(sum(row["correct"] for row in items) / n, 3) if n else 0.0,
            recall_when_present=round(
                sum(row["correct"] for row in items if row["present"]) / present, 3
            ) if present else 0.0,
            exact_slot_score=round(sum(row["slot_score"] for row in items
                                       if row["kind"] == "exact") /
                                   max(1, sum(row["kind"] == "exact" for row in items)), 3),
            paraphrase_slot_score=round(sum(row["slot_score"] for row in items
                                            if row["kind"] == "paraphrase") /
                                        max(1, sum(row["kind"] == "paraphrase" for row in items)), 3),
        )
    return result


def report(out):
    out = Path(out)
    result = {}
    for label in ("base", "ft"):
        path = out / f"eval-{label}-summary.json"
        if path.exists():
            result[label] = json.loads(path.read_text())
    (out / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def train(data_dir, model, out, iters=160, batch_size=4, max_seq_length=256,
          learning_rate=0.00003, num_layers=12, seed=42,
          resume_adapter_file=None):
    from . import run
    run.train(data_dir, model, out, iters=iters, batch_size=batch_size,
              max_seq_length=max_seq_length, learning_rate=learning_rate,
              num_layers=num_layers, seed=seed,
              resume_adapter_file=resume_adapter_file)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("data_dir", type=Path, metavar="DATA")
    b.add_argument("--model", type=Path, required=True)
    b.add_argument("--train-logs", type=int, default=48)
    b.add_argument("--valid-logs", type=int, default=8)
    b.add_argument("--facts", type=int, default=4)
    b.add_argument("--budget", type=int, default=128)
    b.add_argument("--include-full", action="store_true")
    s = sub.add_parser("selector")
    s.add_argument("data_dir", type=Path, metavar="DATA")
    s.add_argument("out", type=Path)
    s.add_argument("--iters", type=int, default=250)
    s.add_argument("--learning-rate", type=float, default=0.05)
    c = sub.add_parser("chat")
    c.add_argument("data_dir", type=Path, metavar="DATA")
    c.add_argument("selector", type=Path)
    c.add_argument("--model", type=Path, required=True)
    t = sub.add_parser("train")
    t.add_argument("data_dir", type=Path, metavar="DATA")
    t.add_argument("model", type=Path)
    t.add_argument("out", type=Path)
    t.add_argument("--iters", type=int, default=160)
    t.add_argument("--batch-size", type=int, default=4)
    t.add_argument("--max-seq-length", type=int, default=256)
    t.add_argument("--learning-rate", type=float, default=0.00003)
    t.add_argument("--num-layers", type=int, default=12)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--resume-adapter-file", type=Path)
    e = sub.add_parser("eval")
    e.add_argument("data_dir", type=Path, metavar="DATA")
    e.add_argument("model", type=Path)
    e.add_argument("out", type=Path)
    e.add_argument("--label", required=True)
    e.add_argument("--adapter", type=Path)
    e.add_argument("--selector", type=Path)
    e.add_argument("--cache-full", action="store_true")
    r = sub.add_parser("report")
    r.add_argument("out", type=Path)
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    if command == "build":
        build(**args)
    elif command == "selector":
        train_selector(**args)
    elif command == "chat":
        chat(**args)
    elif command == "train":
        train(**args)
    elif command == "eval":
        evaluate(**args)
    else:
        report(**args)


if __name__ == "__main__":
    main()
