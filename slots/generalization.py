"""Held-out long-context transfer benchmark for the slot reader."""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from . import data, hard

LENGTHS = (4096, 8192)
TRAIN_TEMPLATES = (
    "The vault label for {name} is {code}.",
    "{name} maps to token {code}.",
    "Store {name} under identifier {code}.",
)
VALID_TEMPLATES = (
    "For {name}, retrieve token {code}.",
    "Token {code} is registered to {name}.",
    "Use {code} when addressing {name}.",
)
QUESTION_TEMPLATES = (
    "Which reference should be supplied for {name}?",
    "What identifier is paired with {name}?",
)
EVAL_POLICIES = ("recent", "keyword", "learned", "oracle", "full")


def count_tokens_for(tokenizer):
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False))


def load_tokenizer(model):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(model))


def make_log(seed, length_tokens, count_tokens, fact_count, templates):
    rng = random.Random(seed)
    names = list(data.names())
    sites = rng.sample(names, fact_count)
    available = [name for name in names if name not in sites]
    codes = rng.sample(available, fact_count)
    facts = dict(zip(sites, codes))
    fact_lines = [rng.choice(templates).format(name=site, code=code)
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
        questions.append(dict(
            kind="exact", question=rng.choice(QUESTION_TEMPLATES).format(name=site),
            name=site, gold=code,
        ))
        questions.append(dict(
            kind="paraphrase", question=rng.choice(QUESTION_TEMPLATES).format(name=site),
            name=site, gold=code,
        ))
    absent = [name for name in names if name not in facts]
    for name in rng.sample(absent, 2):
        questions.append(dict(
            kind="absent", question=rng.choice(QUESTION_TEMPLATES).format(name=name),
            name=name, gold="unknown",
        ))
    return dict(seed=seed, length=length_tokens, text=text, facts=facts,
                fact_positions=fact_positions, questions=questions)


def build(data_dir, model, seed=20261301, train_logs=16, valid_logs=4,
          facts=4, budget=128):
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
        for index in range(total):
            length = LENGTHS[index % len(LENGTHS)]
            templates = TRAIN_TEMPLATES if split == "train" else VALID_TEMPLATES
            logs.append(dict(split=split, **make_log(
                next_seed, length, count_tokens, facts, templates)))
            next_seed += 1
    (data_dir / "logs.json").write_text(json.dumps(logs))

    X, y, splits = [], [], []
    for log in logs:
        labels = set(log["fact_positions"])
        for index, line in enumerate(log["text"].splitlines()):
            X.append(hard.features(line))
            y.append(1.0 if index in labels else 0.0)
            splits.append(log["split"])
    np.savez(data_dir / "selector-data.npz", X=np.stack(X),
             y=np.array(y, dtype=np.float32), split=np.array(splits))
    meta = dict(seed=seed, train_logs=train_logs, valid_logs=valid_logs,
                facts=facts, budget=budget, lengths=LENGTHS,
                train_templates=TRAIN_TEMPLATES,
                validation_templates=VALID_TEMPLATES,
                eval_policies=EVAL_POLICIES)
    (data_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta))


def train_selector(data_dir, out):
    return hard.train_selector(data_dir, out)


def evaluate(data_dir, model, out, label, adapter=None, selector=None):
    from mlx_lm import load
    from mlx_lm.generate import batch_generate

    data_dir, out = Path(data_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((data_dir / "meta.json").read_text())
    logs = [row for row in json.loads((data_dir / "logs.json").read_text())
            if row["split"] == "validation"]
    tokenizer = load_tokenizer(model)
    count_tokens = count_tokens_for(tokenizer)
    selector = hard.load_selector(selector or (data_dir / "selector.safetensors"))
    lm, tok = load(str(model), adapter_path=str(adapter) if adapter else None)
    rows = []
    for policy in EVAL_POLICIES:
        prompts, items = [], []
        for log in logs:
            for question in log["questions"]:
                slots = hard.select_policy(
                    log, question, policy, meta["budget"], count_tokens,
                    selector, canonical=False,
                )
                messages = [
                    dict(role="system", content=hard.SYSTEM),
                    dict(role="user", content=hard.prompt(slots, question["question"])),
                ]
                prompts.append(tok.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True,
                    enable_thinking=False,
                ))
                items.append((log, question, slots))
        texts = []
        for start in range(0, len(prompts), 4):
            response = batch_generate(lm, tok, prompts[start:start + 4],
                                      max_tokens=12, verbose=False)
            texts.extend(response.texts)
        for (log, question, slots), text in zip(items, texts):
            answer = hard.extract_answer(text)
            present = question["gold"] != "unknown" and (
                question["gold"].lower() in slots.lower())
            correct = (answer == "unknown") if question["gold"] == "unknown" else (
                question["gold"].lower() in text.lower())
            rows.append(dict(
                seed=log["seed"], length=log["length"], policy=policy,
                kind=question["kind"], question=question["question"],
                gold=question["gold"], present=present, raw=text,
                answer=answer, correct=correct,
                slot_score=correct if present else (answer == "unknown"),
                tokens=count_tokens(slots),
            ))
    path = out / f"eval-{label}.jsonl"
    with path.open("w") as handle:
        for row in rows:
            print(json.dumps(row), file=handle)
    summary = summarize(rows)
    (out / f"eval-{label}-summary.json").write_text(
        json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["policy"], row["length"])].append(row)
    result = {}
    for (policy, length), items in groups.items():
        key = f"{policy}@{length}"
        n = len(items)
        present = sum(row["present"] for row in items)
        result[key] = dict(
            policy=policy, length=length, n=n, present=present,
            recall=round(sum(row["correct"] for row in items) / n, 3),
            slot_score=round(sum(row["slot_score"] for row in items) / n, 3),
            unknown_accuracy=round(sum(
                row["correct"] for row in items if row["kind"] == "absent"
            ) / max(1, sum(row["kind"] == "absent" for row in items)), 3),
        )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("data_dir", type=Path)
    b.add_argument("--model", type=Path, required=True)
    b.add_argument("--train-logs", type=int, default=16)
    b.add_argument("--valid-logs", type=int, default=4)
    b.add_argument("--facts", type=int, default=4)
    b.add_argument("--budget", type=int, default=128)
    s = sub.add_parser("selector")
    s.add_argument("data_dir", type=Path)
    s.add_argument("out", type=Path)
    e = sub.add_parser("eval")
    e.add_argument("data_dir", type=Path)
    e.add_argument("model", type=Path)
    e.add_argument("out", type=Path)
    e.add_argument("--label", required=True)
    e.add_argument("--adapter", type=Path)
    e.add_argument("--selector", type=Path)
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    if command == "build":
        build(**args)
    elif command == "selector":
        train_selector(**args)
    else:
        evaluate(**args)


if __name__ == "__main__":
    main()
