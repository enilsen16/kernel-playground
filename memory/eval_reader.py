"""Select on synthetic validation, then compare reader checkpoints on BABILong."""
import argparse
import copy
import json
import sys
from pathlib import Path

from .assets import ROOT
from .babilong import dataset, split, LIMIT
from .babilong_report import locations
from .reader_data import TRAIN, stories
from .runtime import Memory

sys.path.insert(0, str(ROOT / "upstream"))
from fwem.eval import benchmarks
from fwem.eval.sample import Sample

RESULTS = TRAIN


def sample(person, room):
    return Sample("babilong", "synthetic", "synthetic", "", f"Where is {person}?",
                  [room], task="qa1")


def validate(m):
    logs = list(map(json.loads, (TRAIN / "loss.jsonl").read_text().splitlines()))
    scores = []
    with (RESULTS / "reader-validation.jsonl").open("x") as f:
        for epoch in [0] + [x["epoch"] for x in logs]:
            if epoch:
                m.load_reader(TRAIN / f"epoch-{epoch}.safetensors")
            correct = 0
            for i, row in enumerate(stories()):
                if row["split"] != "validation":
                    continue
                state = m.restore(TRAIN / f"{i}.safetensors")
                for person, room in row["targets"].items():
                    s = sample(person, room)
                    query = benchmarks.prompt(s, "")[1]["content"]
                    result = m.ask(query, state, limit=LIMIT)
                    score = int(benchmarks.score(s, result["answer"])["score"])
                    correct += score
                    print(json.dumps(dict(epoch=epoch, story=i, person=person, gold=room,
                                          score=score, **result)), file=f, flush=True)
            print(epoch, correct, "/ 24", flush=True)
            scores.append(correct)
    # Always evaluate a trained checkpoint, even when the baseline beats it.
    best = max(range(1, len(scores)), key=scores.__getitem__)
    decision = dict(validation_correct=scores, selected_epoch=best)
    (RESULTS / "reader-selection.json").write_text(json.dumps(decision) + "\n")
    print(decision)


def benchmark(m):
    best = json.loads((RESULTS / "reader-selection.json").read_text())["selected_epoch"]
    m.load_reader(TRAIN / f"epoch-{best}.safetensors")
    adapter = m.reader_adapter
    baseline = list(map(json.loads, Path("results/fwem/babilong.jsonl").read_text().splitlines()))
    out = RESULTS / "reader-babilong.jsonl"
    done = list(map(json.loads, out.read_text().splitlines())) if out.exists() else []
    assert len(baseline) == 100
    assert all(r["epoch"] == best and r["id"] == baseline[i]["id"] for i, r in enumerate(done))
    with out.open("a") as f:
        for i, (row, source) in enumerate(zip(baseline, dataset(), strict=True)):
            if i < len(done):
                continue
            prefix, recent = split(m.encode(source["input"].strip()))
            tail = m.tok.decode(recent)
            person = row["question"].split()[-1].rstrip("?")
            evicted = not locations(tail, person)
            original = row["fwem"]
            assert source["target"] == row["gold"] and row["question"] == source["question"].strip()
            # Before the first read the two models are identical by construction.
            result = original.copy()
            replay = None
            if original["reads"]:
                s = sample(person, row["gold"])
                # Keep the expensive, label-free writes for later reader experiments.
                snapshot = TRAIN / f"{row['id']}.safetensors"
                if snapshot.exists():
                    state = m.restore(snapshot)
                else:
                    state = m.write(prefix)
                    tmp = TRAIN / "qa1.tmp.safetensors"
                    m.save(tmp, state)
                    tmp.replace(snapshot)
                query = benchmarks.prompt(s, tail)[1]["content"]
                cache = m.lm.make_cache()
                h = m.text(m.prompt_ids(query), cache)
                m.reader_adapter = None
                replay = m._decode(h, copy.deepcopy(cache), state, LIMIT, None, None)
                replay.update(benchmarks.score(s, replay["answer"]))
                m.reader_adapter = adapter
                result = m._decode(h, cache, state, LIMIT, None, None)
                result.update(benchmarks.score(s, result["answer"]))
                print(i, original["answer"], "=>", result["answer"], row["gold"], flush=True)
            record = dict(id=row["id"], epoch=best, evicted=evicted, gold=row["gold"],
                          original=original, replay=replay, trained=result)
            print(json.dumps(record), file=f, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("validate", "benchmark"))
    args = parser.parse_args()
    (validate if args.mode == "validate" else benchmark)(Memory())
