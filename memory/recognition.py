"""Paired, forced-choice recognition using the saved capacity stores."""
import argparse
import json
import random
from pathlib import Path

from .capacity import SMALL, STAGES, document, facts, probes

LABELS = "ABCD"


def trials(n, rows):
    for group, indices in probes(n).items():
        # Keep exactly the same first ten questions across the larger stores.
        pool = 10 if group == "first" and n >= 10 else max(4, n)
        rng = random.Random(731 * pool + indices.start)
        slots = list(range(len(indices)))
        rng.shuffle(slots)
        for i, slot in zip(indices, slots):
            site, expected = rows[i]
            others = rng.sample([rows[j][1] for j in range(pool) if j != i], 3)
            others.insert(slot % 4, expected)
            for order in range(2):
                options = others[2:] + others[:2] if order else others
                yield dict(stage=n, group=group, position=i + 1, site=site, order=order,
                           options=options, target=LABELS[options.index(expected)])


def prompt(trial):
    options = "\n".join(f"{label}. {value}" for label, value in zip(LABELS, trial["options"]))
    return (f"According to the field log, what is the radio call sign for {trial['site']} station?"
            f"\n{options}\nAnswer with only the correct letter (A, B, C, or D).")


def run(small, cumulative, out, fixed_reads=None):
    from .runtime import Memory
    rows = facts()
    model = Memory()
    blind = {}
    with out.open("x") as f:
        for n in SMALL + STAGES:
            directory = small if n in SMALL else cumulative
            store = model.restore(directory / f"{n}.safetensors")
            results = []
            for trial in trials(n, rows):
                q = prompt(trial)
                if q not in blind:
                    blind[q] = model.ask(q, choices=LABELS)
                result = model.ask(q, store, choices=LABELS, fixed_reads=fixed_reads)
                record = dict(**trial, blind=blind[q], memory=result)
                if n == 10:
                    record["context"] = model.ask(document(rows[:10]) + "\n" + q, choices=LABELS)
                print(json.dumps(record), file=f, flush=True)
                results.append(record)
            print(n, len(results), {k: sum(r[k]["answer"] == r["target"] for r in results)
                                    for k in ("blind", "memory", "context") if k in results[0]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("small", "cumulative", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--fixed-reads", type=int)
    run(**vars(parser.parse_args()))
