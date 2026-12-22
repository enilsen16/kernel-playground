"""Offline dataset generation and evaluation for numeric kernel questions."""
import argparse
from collections import Counter, defaultdict
import http.client
import json
from pathlib import Path
import random
import sys

from .dataset import (ROOT, SOURCES, SPLITS, chat, digest, generate, number,
                      records, unique, write_rows)


def build(args):
    if args.count < 0:
        raise ValueError("count cannot be negative")
    if any((args.shapes, args.source, args.license)) and not all((args.shapes, args.source, args.license)):
        raise ValueError("supply --shapes with --source and --license")
    candidates = list(generate(args.seed, args.count, args.shapes))
    rows = unique(candidates)
    random.Random(args.seed).shuffle(rows)
    manifest = {
        "version": 1, "seed": args.seed, "requested_shapes": args.count,
        "duplicates_removed": len(candidates)-len(rows),
        "inputs": {p: digest((ROOT/p).read_bytes()) for p in SOURCES},
        "splits": {},
    }
    if args.shapes:
        manifest["import"] = dict(name=args.shapes.name, source=args.source,
                                  license=args.license, sha256=digest(args.shapes.read_bytes()))
    out = args.directory
    out.mkdir(parents=True)
    (out/"chat").mkdir()
    for split in SPLITS:
        subset = [r for r in rows if r["split"] == split]
        manifest["splits"][split] = dict(count=len(subset), tasks=Counter(r["task"] for r in subset))
        write_rows(out/f"{split}.prompts.jsonl",
                   (dict(id=r["id"], task=r["task"], prompt=r["prompt"]) for r in subset))
        if split != "test":
            write_rows(out/"chat"/f"{split}.jsonl", (chat(r) for r in subset))
    write_rows(out/"references.jsonl", rows)
    manifest["files"] = {str(p.relative_to(out)): digest(p.read_bytes())
                         for p in sorted(out.rglob("*.jsonl"))}
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True)+"\n")
    print({k: v["count"] for k, v in manifest["splits"].items()})


def checked(directory, name):
    manifest = json.loads((directory/"manifest.json").read_text())
    path = directory/name
    if manifest["files"][name] != digest(path.read_bytes()):
        raise ValueError(f"dataset changed since build: {name}")
    return records(path)


def baseline(args):
    """Predict the most frequent training answer for each task."""
    counts = defaultdict(Counter)
    for row in checked(args.directory, "references.jsonl"):
        if row["split"] == "train":
            counts[row["task"]][row["answer"]] += 1
    guesses = {task: min(c, key=lambda a: (-c[a], a)) for task, c in counts.items()}
    prompts = checked(args.directory, f"{args.split}.prompts.jsonl")
    write_rows(args.output, (dict(id=p["id"], answer=guesses[p["task"]], model="train-mode")
                             for p in prompts if p["task"] in guesses))


def infer(args):
    # A literal loopback address, no proxy, redirects, tools or credential handling.
    prompts = checked(args.directory, f"{args.split}.prompts.jsonl")
    with args.output.open("x", encoding="utf8") as out:
        for row in prompts:
            request = dict(model=args.model, temperature=0, max_tokens=128,
                           messages=[{"role": "user", "content": row["prompt"]}])
            conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=120)
            try:
                conn.request("POST", "/v1/chat/completions", json.dumps(request),
                             {"Content-Type": "application/json"})
                response = conn.getresponse()
                if response.status != 200:
                    raise ValueError(f"local model returned HTTP {response.status}")
                answer = json.load(response)["choices"][0]["message"]["content"]
                if not isinstance(answer, str):
                    raise ValueError("model response must be text")
                print(json.dumps(dict(id=row["id"], answer=answer, model=args.model)),
                      file=out, flush=True)
            finally:
                conn.close()


def evaluate(refs, predictions):
    expected = {r["id"]: r for r in refs}
    answers = {}
    for p in predictions:
        key = p["id"]
        if not isinstance(key, str) or key not in expected or key in answers:
            raise ValueError(f"unknown or repeated prediction ID: {key}")
        answers[key] = p
    results = []
    for key, ref in expected.items():
        answer = answers.get(key, {}).get("answer")
        if key not in answers:
            status = "missing"
        else:
            try:
                status = "correct" if number(answer) == number(ref["answer"]) else "wrong"
            except ValueError:
                status = "invalid"
        results.append(dict(id=key, task=ref["task"], status=status, prediction=answer,
                            expected=ref["answer"]))
    return results


def metrics(results):
    counts = Counter(r["status"] for r in results)
    return dict(total=len(results), correct=counts["correct"], wrong=counts["wrong"],
                missing=counts["missing"], invalid=counts["invalid"],
                accuracy=counts["correct"]/len(results))


def score(args):
    refs = [r for r in checked(args.directory,"references.jsonl") if r["split"] == args.split]
    predictions = list(records(args.predictions))
    if any("model" in p and not isinstance(p["model"], str) for p in predictions):
        raise ValueError("model name must be a string")
    models = {p.get("model") for p in predictions}
    if len(models) > 1:
        raise ValueError("mixed model names in one prediction file")
    results = evaluate(refs, predictions)
    by_task = defaultdict(list)
    for r in results:
        by_task[r["task"]].append(r)
    summary = dict(split=args.split, model=next(iter(models), None), overall=metrics(results),
                   tasks={task: metrics(group) for task, group in by_task.items()},
                   predictions_sha256=digest(args.predictions.read_bytes()),
                   dataset_sha256=digest((args.directory/"manifest.json").read_bytes()))
    args.output.mkdir(parents=True)
    write_rows(args.output/"scores.jsonl", results)
    if args.split == "train":
        write_rows(args.output/"accepted.jsonl",
                   (chat(ref, str(r["prediction"]).strip()) for ref, r in zip(refs, results)
                    if r["status"] == "correct"))
    (args.output/"report.json").write_text(json.dumps(summary, indent=2, sort_keys=True)+"\n")
    print(json.dumps(summary["overall"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for func, description in (
        (build, "Generate a new dataset and reference answers"),
        (baseline, "Guess each task's most frequent training answer"),
        (infer, "Send prompts to a local chat completions server"),
        (score, "Grade predictions and export correct training responses"),
    ):
        cmd = commands.add_parser(func.__name__, help=description, description=description)
        cmd.set_defaults(func=func)
        cmd.add_argument("directory", type=Path)
        if func is build:
            cmd.add_argument("--count", type=int, default=300, help="number of synthetic shapes")
            cmd.add_argument("--seed", type=int, default=42)
            cmd.add_argument("--shapes", type=Path)
            cmd.add_argument("--source")
            cmd.add_argument("--license")
        else:
            if func is infer:
                cmd.add_argument("--model", required=True)
                cmd.add_argument("--port", type=int, default=8080)
            elif func is score:
                cmd.add_argument("predictions", type=Path)
            cmd.add_argument("output", type=Path)
            cmd.add_argument("--split", choices=SPLITS, default="valid")
    args = parser.parse_args()
    try:
        args.func(args)
    except (ValueError, KeyError, OSError, IndexError, http.client.HTTPException) as exc:
        sys.exit(f"lab: {exc}")


if __name__ == "__main__":
    main()
