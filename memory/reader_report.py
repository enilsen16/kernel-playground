"""Audit paired reader scores and validation story dependence."""
import json
from collections import Counter
from itertools import permutations
from statistics import mean

from .reader_data import PEOPLE, TRAIN


def paired(rows):
    def total(key, field):
        return sum(int(row[key][field]) for row in rows)

    return dict(n=len(rows), original=total("original", "score"), trained=total("trained", "score"),
                helped=sum(r["trained"]["score"] > r["original"]["score"] for r in rows),
                hurt=sum(r["trained"]["score"] < r["original"]["score"] for r in rows),
                original_reads=total("original", "reads"), trained_reads=total("trained", "reads"),
                kitchen_gold=sum(r["gold"] == "kitchen" for r in rows),
                kitchen_original=sum("kitchen" in r["original"]["answer"].lower() for r in rows),
                kitchen_trained=sum("kitchen" in r["trained"]["answer"].lower() for r in rows))


def validation(rows):
    # All six prompts per person are identical. Permuting stored answers across
    # stories exactly simulates assigning each question a different memory.
    from fwem.eval.metrics import babilong_match, strip_thinking

    by_name = {p: sorted((r for r in rows if r["person"] == p), key=lambda r: r["story"])
               for p in PEOPLE}
    assert all(len(v) == 6 for v in by_name.values())
    pairs = [[sum(babilong_match(v[i]["gold"], strip_thinking(v[j]["answer"]),
                                 f"Where is {p}?", "qa1") for p, v in by_name.items())
              for j in range(6)] for i in range(6)]
    scores = [sum(pairs[i][j] for i, j in enumerate(perm)) for perm in permutations(range(6))]
    assert scores[0] == sum(r["score"] for r in rows)
    return dict(correct=scores[0], reads=sum(r["reads"] for r in rows),
                permutation_histogram=dict(sorted(Counter(scores).items())),
                permutations_matching_or_better=sum(x >= scores[0] for x in scores))


def report(folder):
    def load(name):
        return list(map(json.loads, (folder / name).read_text().splitlines()))

    rows = load("reader-babilong.jsonl")
    val = load("reader-validation.jsonl")
    logs = load("loss.jsonl")
    assert len(rows) == 100 and len({r["id"] for r in rows}) == 100
    assert all(r["original"] == r["replay"] if r["original"]["reads"]
               else r["original"] == r["trained"] for r in rows)
    return dict(loss=[mean(r["losses"]) for r in logs],
                validation=[validation([r for r in val if r["epoch"] == epoch])
                            for epoch in range(len(logs) + 1)],
                all=paired(rows), evicted=paired([r for r in rows if r["evicted"]]),
                visible=paired([r for r in rows if not r["evicted"]]))


if __name__ == "__main__":
    import sys
    from .assets import ROOT
    sys.path.insert(0, str(ROOT / "upstream"))
    print(json.dumps(report(TRAIN), indent=2))
