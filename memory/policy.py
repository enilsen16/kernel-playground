"""Train and evaluate a Qwen3-1.7B sentence-retention policy for FWEM."""
import argparse
import json
import re
from pathlib import Path

from .reader_data import stories

SYSTEM = "Classify the line for memory retention. Reply with only KEEP or DROP."


def sentences(text):
    return [line.strip() for line in re.split(r"(?<=[.!?])\s+", text.strip())
            if line.strip()]


def rows(split):
    for story in stories():
        if story["split"] != split:
            continue
        lines = sentences(story["text"])
        for person in story["targets"]:
            question = f"Where is {person}?"
            for line in lines:
                answer = "KEEP" if person in line else "DROP"
                yield dict(messages=[
                    dict(role="system", content=SYSTEM),
                    dict(role="user", content=f"Question: {question}\nLine: {line}"),
                    dict(role="assistant", content=answer),
                ])


def build(out):
    out = Path(out)
    if out.exists():
        raise FileExistsError("Choose a new policy data directory")
    (out / "chat").mkdir(parents=True)
    counts = {}
    for split, name in (("train", "train"), ("validation", "valid")):
        data = list(rows(split))
        with (out / "chat" / f"{name}.jsonl").open("w") as handle:
            for row in data:
                print(json.dumps(row), file=handle)
        counts[name] = len(data)
    (out / "meta.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(json.dumps(counts))


def build_babilong(out, train_limit=16, valid_limit=8):
    from .assets import ROOT
    from .babilong import dataset, split

    out = Path(out)
    if out.exists():
        raise FileExistsError("Choose a new policy data directory")
    (out / "chat").mkdir(parents=True)
    source = dataset()
    from .runtime import Memory
    tokenizer_model = Memory()
    rows = [json.loads(line) for line in
            Path("results/fwem/babilong.jsonl").read_text().splitlines()]
    rows = [row for row in rows if row["evicted"]]
    counts = {}
    for split_name, selected in (("train", rows[:train_limit]),
                                 ("validation", rows[train_limit:train_limit + valid_limit])):
        examples = []
        for row in selected:
            index = int(row["id"].rsplit("-", 1)[1])
            prefix, _ = split(tokenizer_model.encode(source[index]["input"].strip()))
            text = tokenizer_model.tok.decode(prefix)
            person = source[index]["question"].strip().split()[-1].rstrip("?")
            for line in sentences(text):
                examples.append(dict(messages=[
                    dict(role="system", content=SYSTEM),
                    dict(role="user", content=f"Question: Where is {person}?\nLine: {line}"),
                    dict(role="assistant", content="KEEP" if person in line else "DROP"),
                ]))
        with (out / "chat" / ("train.jsonl" if split_name == "train" else "valid.jsonl")).open("w") as handle:
            for example in examples:
                print(json.dumps(example), file=handle)
        counts[split_name] = len(examples)
    (out / "meta.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(json.dumps(counts))


def evaluate(data_dir, model, adapter, out):
    from mlx_lm import load
    from mlx_lm.generate import batch_generate

    rows = list(rows_for_eval())
    lm, tok = load(str(model), adapter_path=str(adapter))
    prompts = []
    for row in rows:
        messages = [
            dict(role="system", content=SYSTEM),
            dict(role="user", content=f"Question: {row['question']}\nLine: {row['line']}"),
        ]
        prompts.append(tok.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            enable_thinking=False,
        ))
    texts = []
    for start in range(0, len(prompts), 16):
        texts.extend(batch_generate(lm, tok, prompts[start:start + 16],
                                    max_tokens=4, verbose=False).texts)
    result = []
    for row, text in zip(rows, texts):
        answer = "KEEP" if "KEEP" in text.upper() else "DROP"
        result.append(dict(**row, raw=text, answer=answer,
                           correct=answer == row["gold"]))
    summary = dict(
        n=len(result), correct=sum(row["correct"] for row in result),
        precision=sum(row["answer"] == row["gold"] == "KEEP" for row in result) /
        max(1, sum(row["answer"] == "KEEP" for row in result)),
        recall=sum(row["answer"] == row["gold"] == "KEEP" for row in result) /
        max(1, sum(row["gold"] == "KEEP" for row in result)),
    )
    Path(out).write_text(json.dumps(dict(summary=summary, rows=result), indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def rows_for_eval():
    for story in stories():
        if story["split"] != "validation":
            continue
        for person in story["targets"]:
            for line in sentences(story["text"]):
                yield dict(story=story, question=f"Where is {person}?", line=line,
                           gold="KEEP" if person in line else "DROP")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("out", type=Path)
    bb = sub.add_parser("build-babilong")
    bb.add_argument("out", type=Path)
    bb.add_argument("--train-limit", type=int, default=16)
    bb.add_argument("--valid-limit", type=int, default=8)
    e = sub.add_parser("eval")
    e.add_argument("data_dir", type=Path)
    e.add_argument("model", type=Path)
    e.add_argument("adapter", type=Path)
    e.add_argument("out", type=Path)
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    if command == "build":
        build(**args)
    elif command == "build-babilong":
        build_babilong(**args)
    else:
        evaluate(**args)


if __name__ == "__main__":
    main()
