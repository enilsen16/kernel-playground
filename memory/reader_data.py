"""Balanced synthetic movement stories for the FWEM reader experiment."""
import json
import os
from pathlib import Path
import random
from .assets import ROOT

PEOPLE = ("Mary", "Daniel", "John", "Sandra")
ROOMS = ("bathroom", "bedroom", "garden", "hallway", "kitchen", "office")
VERBS = ("journeyed", "moved", "went", "travelled", "went back")
TRAIN = Path(os.environ.get("FWEM_READER_DIR", ROOT / "reader-training"))


def stories():
    rng = random.Random(619)
    # Every six stories, each person ends in each room exactly once.
    for block in range(5):
        order = rng.sample(ROOMS, len(ROOMS))
        shifts = rng.sample(range(6), len(PEOPLE))
        for i in range(6):
            targets = {p: order[(i + shift) % 6] for p, shift in zip(PEOPLE, shifts)}
            moves = []
            for last in (False, True):
                for p in rng.sample(PEOPLE, len(PEOPLE)):
                    room = targets[p] if last else rng.choice([r for r in ROOMS if r != targets[p]])
                    moves.append(f"{p} {rng.choice(VERBS)} to the {room}.")
            yield dict(split="train" if block < 4 else "validation",
                       text=" ".join(moves), targets=targets)


def generate():
    from .runtime import Memory
    TRAIN.mkdir(exist_ok=True)
    m = Memory()
    data = list(stories())
    path = TRAIN / "stories.json"
    encoded = json.dumps(data, indent=2)
    if path.exists() and path.read_text() != encoded:
        raise ValueError("Existing stores use different stories")
    path.write_text(encoded)
    for i, row in enumerate(data):
        out = TRAIN / f"{i}.safetensors"
        if not out.exists():
            state = m.write(m.encode(row["text"]))
            tmp = TRAIN / f"{i}.tmp.safetensors"
            m.save(tmp, state)
            tmp.replace(out)
            print(i, row["split"], flush=True)


if __name__ == "__main__":
    generate()
