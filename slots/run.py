"""Build, fine-tune and evaluate the fixed-size slot memory experiment."""
import argparse
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from . import data, select

TRAIN_POLICIES = ("recent", "keyword", "salient")
EVAL_POLICIES = ("recent", "keyword", "salient", "full")
LENGTHS = (512, 1024, 2048)


def token_counter(tokenizer):
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False))


def load_tokenizer(model):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(model))


def build(data_dir, model, seed=20261222, train_logs=48, valid_logs=6,
          facts=4, budget=128):
    data_dir = Path(data_dir)
    if data_dir.exists():
        raise FileExistsError("Choose a new output directory")
    (data_dir / "chat").mkdir(parents=True)
    tokenizer = load_tokenizer(model)
    count_tokens = token_counter(tokenizer)
    logs = []
    next_seed = seed
    for split, total in (("train", train_logs), ("validation", valid_logs)):
        for i in range(total):
            length = LENGTHS[i % len(LENGTHS)]
            logs.append(dict(split=split, **data.make_log(
                next_seed, length, count_tokens, fact_count=facts)))
            next_seed += 1
    (data_dir / "logs.json").write_text(json.dumps(logs))
    for split, name in (("train", "train"), ("validation", "valid")):
        rows = []
        for log in logs:
            if log["split"] != split:
                continue
            for question in log["questions"]:
                for policy in TRAIN_POLICIES:
                    slots = select.select(log["text"], question["question"], policy,
                                          budget, count_tokens, log["facts"])
                    answer = question["gold"] if question["gold"] in slots else "unknown"
                    rows.append(data.chat_row(slots, question["question"], answer))
        with (data_dir / "chat" / f"{name}.jsonl").open("w") as f:
            for row in rows:
                print(json.dumps(row), file=f)
    meta = dict(seed=seed, train_logs=train_logs, valid_logs=valid_logs,
                facts=facts, budget=budget, lengths=LENGTHS,
                train_policies=TRAIN_POLICIES)
    (data_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta))


def train(data_dir, model, out, iters=120, batch_size=4, max_seq_length=256,
          learning_rate=0.00003, num_layers=12, seed=42,
          resume_adapter_file=None):
    out = Path(out)
    if out.exists():
        raise FileExistsError("Choose a new output directory")
    out.mkdir(parents=True)
    args = [
        sys.executable, "-m", "mlx_lm.lora", "--train",
        "--model", str(model), "--data", str(Path(data_dir) / "chat"),
        "--adapter-path", str(out / "checkpoints"), "--mask-prompt",
        "--batch-size", str(batch_size), "--num-layers", str(num_layers),
        "--max-seq-length", str(max_seq_length), "--learning-rate", str(learning_rate),
        "--seed", str(seed), "--iters", str(iters), "--steps-per-report", "10",
        "--val-batches", "4", "--steps-per-eval", str(max(20, iters // 3)),
        "--save-every", str(max(20, iters // 2)),
    ]
    if resume_adapter_file is not None:
        args += ["--resume-adapter-file", str(resume_adapter_file)]
    env = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    with (out / "train.log").open("x") as log:
        subprocess.run(args, check=True, stdout=log, stderr=subprocess.STDOUT, env=env)
    print(out / "checkpoints")


def extract_answer(text):
    text = text.strip().lower()
    match = re.search(r"\b\d{5}\b", text)
    if match:
        return match.group(0)
    if "unknown" in text or "not in" in text or "not mentioned" in text:
        return "unknown"
    return text[:40]


def evaluate(data_dir, model, out, label, adapter=None, limit=None):
    from mlx_lm import load
    from mlx_lm.generate import batch_generate

    data_dir, out = Path(data_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((data_dir / "meta.json").read_text())
    logs = [row for row in json.loads((data_dir / "logs.json").read_text())
            if row["split"] == "validation"]
    tokenizer = load_tokenizer(model)
    count_tokens = token_counter(tokenizer)
    lm, tok = load(str(model), adapter_path=str(adapter) if adapter else None)
    rows = []
    for policy in EVAL_POLICIES:
        prompts, items = [], []
        for log in logs:
            for question in log["questions"]:
                slots = select.select(log["text"], question["question"], policy,
                                      meta["budget"], count_tokens, log["facts"])
                messages = [
                    dict(role="system", content=data.SYSTEM),
                    dict(role="user", content=data.prompt(slots, question["question"])),
                ]
                ids = tok.apply_chat_template(messages, tokenize=True,
                                              add_generation_prompt=True,
                                              enable_thinking=False)
                prompts.append(ids)
                items.append((log["seed"], question, slots))
        texts = []
        for start in range(0, len(prompts), 8):
            response = batch_generate(lm, tok, prompts[start:start + 8],
                                      max_tokens=12, verbose=False)
            texts.extend(response.texts)
        for (seed, question, slots), text in zip(items, texts):
            present = question["gold"] in slots
            answer = extract_answer(text)
            rows.append(dict(
                seed=seed, policy=policy, kind=question["kind"],
                question=question["question"], gold=question["gold"],
                present=present, raw=text, answer=answer,
                correct=answer == question["gold"],
                slot_score=(answer == question["gold"]) if present else (answer == "unknown"),
                tokens=count_tokens(slots),
            ))
        if limit and len(rows) >= limit:
            break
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("data_dir", type=Path, metavar="DATA")
    b.add_argument("--model", type=Path, required=True)
    b.add_argument("--train-logs", type=int, default=48)
    b.add_argument("--valid-logs", type=int, default=6)
    b.add_argument("--facts", type=int, default=4)
    b.add_argument("--budget", type=int, default=128)
    t = sub.add_parser("train")
    t.add_argument("data_dir", type=Path, metavar="DATA")
    t.add_argument("model", type=Path)
    t.add_argument("out", type=Path)
    t.add_argument("--iters", type=int, default=120)
    t.add_argument("--batch-size", type=int, default=4)
    t.add_argument("--max-seq-length", type=int, default=256)
    e = sub.add_parser("eval")
    e.add_argument("data_dir", type=Path, metavar="DATA")
    e.add_argument("model", type=Path)
    e.add_argument("out", type=Path)
    e.add_argument("--label", required=True)
    e.add_argument("--adapter", type=Path)
    e.add_argument("--limit", type=int)
    r = sub.add_parser("report")
    r.add_argument("out", type=Path)
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    if command == "build":
        build(**args)
    elif command == "train":
        train(**args)
    elif command == "eval":
        evaluate(**args)
    else:
        report(**args)


if __name__ == "__main__":
    main()
