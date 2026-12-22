"""Paired wording check on 30 new matrix shapes, without training or validation rows."""
import json
import random
import sys
from pathlib import Path

from .__main__ import checked
from .dataset import digest, example, shape_examples, write_rows


def build(data, out):
    used = {row["group"] for row in checked(data, "references.jsonl")}
    rng = random.Random(2026)
    rows = []
    while len(rows) < 180:
        m, k, n = (rng.randint(2, 2048) for _ in range(3))
        source = "transfer/v1/2026"
        basic = list(shape_examples(m, k, n, source))
        group = basic[0]["group"]
        if group in used:
            continue
        used.add(group)
        intro = f"A has {m} rows and {k} columns. B has {k} rows and {n} columns. "
        questions = {
            "output_size": "How many elements does the matrix AB contain?",
            "flops": "Count the operations for a standard dense AB product, counting each multiply-add as two FLOPs.",
            "storage": "How many bytes in total are needed for A and B in half precision and AB in single precision? Ignore workspace and padding.",
        }
        for row in basic:
            alt = example("reworded_"+row["task"], group, [source],
                          intro+questions[row["task"]], row["answer"])
            row["split"] = alt["split"] = "test"
            rows.extend((row, alt))
    out.mkdir(parents=True)
    write_rows(out/"test.prompts.jsonl", ({k: row[k] for k in ("id", "task", "prompt")} for row in rows))
    write_rows(out/"references.jsonl", rows)
    files = {p.name: digest(p.read_bytes()) for p in sorted(out.glob("*.jsonl"))}
    (out/"manifest.json").write_text(json.dumps(dict(files=files, seed=2026), indent=2)+"\n")


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
