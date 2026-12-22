"""Compare paired Qwen predictions without running MLX."""
import json
from collections import Counter
from pathlib import Path
import sys

from .dataset import number, records


def close(row):
    if row["status"] in ("invalid", "missing"):
        return False
    target = number(row["expected"])
    return abs(number(row["prediction"]) - target) <= abs(target) / 10


def compare(before, after):
    base = {r["id"]: r for r in before}
    tuned = {r["id"]: r for r in after}
    if not base or base.keys() != tuned.keys():
        raise ValueError("Need paired predictions on the same questions")
    tasks = sorted({r["task"] for r in before})
    result = {name: Counter() for name in ["overall", *tasks]}
    for key, old in base.items():
        new = tuned[key]
        if (old["expected"], old["task"]) != (new["expected"], new["task"]):
            raise ValueError(f"Inconsistent references for {key}")
        for group in [result["overall"], result[old["task"]]]:
            group["total"] += 1
            for label, row in [("base", old), ("adapter", new)]:
                group[label+"_exact"] += row["status"] == "correct"
                group[label+"_within_10pct"] += close(row)
                group[label+"_invalid"] += row["status"] in ("invalid", "missing")
            group["gained"] += old["status"] != "correct" and new["status"] == "correct"
            group["lost"] += old["status"] == "correct" and new["status"] != "correct"
    return result


def report(out):
    selection = json.loads((out/"selection.json").read_text())
    step = selection["selected"]
    result = {"selection": selection}
    for split in ("valid", "test"):
        scores = []
        for label in ("base", f"step-{step}"):
            folder = out/f"{label}-{split}"
            stats = json.loads((folder/"report.json").read_text())
            if stats["dataset_sha256"] != result.setdefault("dataset_sha256", stats["dataset_sha256"]):
                raise ValueError("Dataset changed between runs")
            scores.append(list(records(folder/"scores.jsonl")))
        result[split] = compare(*scores)
    return result


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2))
