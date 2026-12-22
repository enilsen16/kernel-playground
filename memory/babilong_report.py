"""Post-hoc QA1 diagnostics. Gold locations never enter model prompts."""
import argparse
import json
import re
from pathlib import Path
from statistics import mean

from .assets import BASE, snapshot
from .babilong import dataset, split


def locations(text, name):
    return re.findall(r"\b" + re.escape(name) +
                      r" (?:journeyed|travelled|went back|went|moved) to the "
                      r"(bathroom|bedroom|garden|hallway|kitchen|office)\.", text)


def summary(rows):
    return dict(stories=len(rows), fwem=sum(int(r["fwem"]["score"]) for r in rows),
                no_reads=sum(int(r["no_reads"]["score"]) for r in rows),
                helped=sum(r["fwem"]["score"] > r["no_reads"]["score"] for r in rows),
                hurt=sum(r["fwem"]["score"] < r["no_reads"]["score"] for r in rows),
                consulted=sum(r["fwem"]["reads"] > 0 for r in rows),
                gate=mean(r["gate"] for r in rows),
                reads=mean(r["fwem"]["reads"] for r in rows))


def report(path):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(snapshot(BASE))
    rows = list(map(json.loads, path.read_text().splitlines()))
    data = dataset()
    if len(rows) != len(data):
        raise ValueError("Expected a finished run")
    groups = {"visible": [], "evicted": []}
    for i, (row, source) in enumerate(zip(rows, data)):
        assert row["id"] == f"qa1-16k-{i:03d}" and row["gold"] == source["target"]
        text = source["input"].strip()
        name = source["question"].split()[-1].rstrip("?")
        prefix, tail = split(tok.encode(text, add_special_tokens=False))
        assert len(prefix) == row["evicted"]
        assert locations(text, name)[-1] == row["gold"]
        visible = locations(tok.decode(tail), name)
        if visible:
            assert visible[-1] == row["gold"]
        else:
            assert locations(tok.decode(prefix), name)[-1] == row["gold"]
        groups["visible" if visible else "evicted"].append(row)
    return dict(all=summary(rows), **{k: summary(v) for k, v in groups.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    print(json.dumps(report(parser.parse_args().path), indent=2))
