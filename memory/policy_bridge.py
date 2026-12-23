"""Feed a Qwen1.7B sentence-retention policy into the FWEM writer."""
import argparse
import json
import re
from pathlib import Path

from .reader_data import stories
from .train_reader import story_question

SYSTEM = "Classify the line for memory retention. Reply with only KEEP or DROP."


def sentences(text):
    return [line.strip() for line in re.split(r"(?<=[.!?])\s+", text.strip())
            if line.strip()]


def classify(lm, tok, question, lines):
    from mlx_lm.generate import batch_generate
    prompts = []
    for line in lines:
        messages = [
            dict(role="system", content=SYSTEM),
            dict(role="user", content=f"Question: {question}\nLine: {line}"),
        ]
        prompts.append(tok.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            enable_thinking=False,
        ))
    texts = []
    for start in range(0, len(prompts), 16):
        texts.extend(batch_generate(lm, tok, prompts[start:start + 16],
                                    max_tokens=4, verbose=False).texts)
    return [line for line, text in zip(lines, texts) if "KEEP" in text.upper()]


def run(policy_model, policy_adapter, store_dir, out, limit_stories=None):
    from mlx_lm import load
    from .runtime import Memory

    policy, tok = load(str(policy_model), adapter_path=str(policy_adapter))
    fwem = Memory()
    records = []
    for index, story in enumerate(stories()):
        if story["split"] != "validation":
            continue
        if limit_stories is not None and index >= 24 + limit_stories:
            break
        lines = sentences(story["text"])
        full_store = fwem.restore(Path(store_dir) / f"{index}.safetensors")
        selected_by_person = {
            person: classify(policy, tok, f"Where is {person}?", lines)
            for person in story["targets"]
        }
        selected = [line for line in lines
                    if any(line in kept for kept in selected_by_person.values())]
        selected_text = " ".join(selected)
        selected_store = fwem.write(fwem.encode(selected_text))
        for person, gold in story["targets"].items():
            question = f"Where is {person}?"
            fwem_question = story_question(person, "")
            full = fwem.ask(fwem_question, full_store, limit=20)
            compressed = fwem.ask(fwem_question, selected_store, limit=20)
            records.append(dict(
                story=index, person=person, gold=gold,
                selected_lines=len(selected), total_lines=len(lines),
                selected_text=selected_text,
                full=full, compressed=compressed,
                full_correct=gold.lower() in full["answer"].lower(),
                compressed_correct=gold.lower() in compressed["answer"].lower(),
            ))
            print(json.dumps(records[-1]), flush=True)
    summary = dict(
        n=len(records),
        full_correct=sum(row["full_correct"] for row in records),
        compressed_correct=sum(row["compressed_correct"] for row in records),
        average_selected_lines=sum(row["selected_lines"] for row in records) / max(1, len(records)),
    )
    Path(out).write_text(json.dumps(dict(summary=summary, rows=records), indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def run_babilong(policy_model, policy_adapter, store_dir, out, limit=3):
    import sys
    from .assets import ROOT
    from .babilong import dataset, split
    from .babilong_report import locations
    sys.path.insert(0, str(ROOT / "upstream"))
    from fwem.eval import benchmarks
    from fwem.eval.sample import Sample
    from mlx_lm import load
    from .runtime import Memory

    policy, tok = load(str(policy_model), adapter_path=str(policy_adapter))
    fwem = Memory()
    source = dataset()
    rows = [json.loads(line) for line in
            Path("results/fwem/babilong.jsonl").read_text().splitlines()]
    rows = [row for row in rows if row["evicted"] and
            (Path(store_dir) / f"{row['id']}.safetensors").exists()][:limit]
    records = []
    for row in rows:
        index = int(row["id"].rsplit("-", 1)[1])
        text = source[index]["input"].strip()
        prefix_ids, tail_ids = split(fwem.encode(text))
        tail = fwem.tok.decode(tail_ids)
        sample = Sample(bench="babilong", id=row["id"], doc=row["id"], task="qa1",
                        context=text, question=source[index]["question"].strip(),
                        golds=[source[index]["target"]], meta={"bin": 16384})
        query = benchmarks.prompt(sample, tail)[1]["content"]
        lines = sentences(fwem.tok.decode(prefix_ids))
        # The policy is query-conditioned.  Classify for the person asked
        # about, rather than unioning evidence for every person in the story.
        person = sample.question.split()[-1].rstrip("?")
        kept = set(classify(policy, tok, f"Where is {person}?", lines))
        selected_indices = [index for index, line in enumerate(lines) if line in kept]
        window = 4
        selected_positions = set()
        for index in selected_indices:
            selected_positions.update(range(max(0, index - window),
                                            min(len(lines), index + window + 1)))
        selected = [line for index, line in enumerate(lines)
                    if index in selected_positions]
        # FWEM rejects an empty write.  Keep an explicit empty marker so a
        # policy that drops every prefix sentence remains measurable.
        selected_text = " ".join(selected) if selected else "No relevant context."
        selected_store = fwem.write(fwem.encode(selected_text))
        full_store = fwem.restore(Path(store_dir) / f"{row['id']}.safetensors")
        full = fwem.ask(query, full_store, limit=20)
        compressed = fwem.ask(query, selected_store, limit=20)
        gold = row["gold"]
        record = dict(id=row["id"], gold=gold, prefix_lines=len(lines),
                      selected_lines=len(selected), full=full, compressed=compressed,
                      full_correct=gold.lower() in full["answer"].lower(),
                      compressed_correct=gold.lower() in compressed["answer"].lower())
        records.append(record)
        print(json.dumps(record), flush=True)
    summary = dict(n=len(records),
                   full_correct=sum(r["full_correct"] for r in records),
                   compressed_correct=sum(r["compressed_correct"] for r in records),
                   selected_lines=sum(r["selected_lines"] for r in records),
                   prefix_lines=sum(r["prefix_lines"] for r in records))
    Path(out).write_text(json.dumps(dict(summary=summary, rows=records), indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-model", type=Path, required=True)
    parser.add_argument("--policy-adapter", type=Path, required=True)
    parser.add_argument("--store-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit-stories", type=int)
    parser.add_argument("--babilong", action="store_true")
    parser.add_argument("--limit", type=int, default=3)
    args = vars(parser.parse_args(argv))
    babilong = args.pop("babilong")
    limit = args.pop("limit")
    if babilong:
        args.pop("limit_stories")
        run_babilong(**args, limit=limit)
    else:
        run(**args)


if __name__ == "__main__":
    main()
