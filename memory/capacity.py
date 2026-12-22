"""Measure paired recall as more assignments are appended to one FWEM store."""
import argparse
import itertools
import json
import random
import re
from pathlib import Path
from time import perf_counter

NAMES = """Amber Azure Black Blue Bright Bronze Cedar Coral Crimson Desert Emerald Forest
Golden Green Grey Ivory Jade Lake Lunar Maple Misty North Ocean Polar Red River
Royal Silent Solar South Stone White""".split()
SITES = """Bay Beach Bridge Brook Canyon Cape Castle Cliff Coast Creek Delta Field Falls
Gate Grove Harbor Hill Island Lake Marsh Mill Mountain Park Peak Point Ridge Rock
Shore Spring Tower Valley Woods""".split()
COLORS = """Copper Silver Yellow Scarlet Purple Violet Orange Pink Brown Gray Indigo Pearl
Ruby Diamond Crystal Steel Iron Brass Arctic Winter Summer Autumn Spring Midnight
Velvet Honey Marble Shadow Storm Thunder Wild Frost""".split()
ANIMALS = """Finch Otter Fox Wolf Bear Tiger Lion Hawk Eagle Owl Crow Deer Rabbit Horse
Whale Dolphin Mouse Bat Falcon Raven Swan Shark Snake Turtle Duck Cat Dog Panda
Dragon Robin Crane Goose""".split()
STAGES = (10, 100, 1000)
SMALL = (1, 2, 5)


def facts():
    rng = random.Random(731)

    def draw(first, second):
        return rng.sample([a + " " + b for a, b in itertools.product(first, second)], 1000)

    return list(zip(draw(NAMES, SITES), draw(COLORS, ANIMALS)))


def probes(n):
    groups = {"first": range(min(n, 10))}
    if n > 10:
        groups.update(middle=range(n // 2 - 5, n // 2 + 5), last=range(n - 10, n))
    return groups


def document(rows):
    return "".join(f"{site} station's radio call sign is {call}.\n" for site, call in rows)


def question(site):
    return (f"According to the field log, what is the radio call sign for {site} station? "
            "Answer with only the two-word call sign.")


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def score(answer, expected):
    tokens = words(answer)
    return any(tokens[i:i + 2] == words(expected) for i in range(len(tokens) - 1))


def run(out, small=False):
    from .runtime import Memory, mx
    out.mkdir(parents=True)
    model = Memory()
    rows = facts()
    store = None
    previous = 0

    def log(**record):
        with (out / "records.jsonl").open("a") as f:
            print(json.dumps(record), file=f)

    def test(stage, group, indices, state, prefix=""):
        hits = 0
        for i in indices:
            site, expected = rows[i]
            start = perf_counter()
            result = model.ask(prefix + question(site), state, limit=12)
            hit = score(result["answer"], expected)
            log(stage=stage, group=group, position=i + 1, site=site, expected=expected,
                correct=hit, seconds=perf_counter() - start, **result)
            hits += hit
        print(stage, group, hits, "/", len(indices), flush=True)

    stages = SMALL if small else STAGES
    for n in stages:
        if small:
            # Isolate set size from interference between successive writes.
            store = None
            previous = 0
        while previous < n:
            end = min(previous + 250, n)
            ids = model.encode(document(rows[previous:end]))
            assert len(ids) <= 4096
            start = perf_counter()
            store = model.write(ids, store)
            elapsed = perf_counter() - start
            log(stage=n, start=previous + 1, end=end, tokens=len(ids),
                write_seconds=elapsed, peak_bytes=mx.get_peak_memory())
            print("write", previous + 1, end, len(ids), round(elapsed, 1), flush=True)
            previous = end
        path = out / f"{n}.safetensors"
        model.save(path, store)
        store = model.restore(path)
        for group, indices in probes(n).items():
            test(n, group, indices, store)
        if n == 10:
            test("context", "first", range(10), None, document(rows[:10]) + "\n")
    if small:
        return  # These questions already have blind and in-context controls.
    unique = sorted({i for n in STAGES for group in probes(n).values() for i in group})
    test("blind", "unique", unique, None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--small", action="store_true", help="independent 1, 2, 5 fact writes")
    args = parser.parse_args()
    run(args.out, args.small)
