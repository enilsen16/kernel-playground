"""Exploratory prompt sensitivity check on previously saved stores."""
import json
import sys
from pathlib import Path

from .capacity import facts, score


def main(small, cumulative):
    from .runtime import Memory
    model = Memory()
    rows = facts()
    for n in (1, 2, 5, 10):
        directory = cumulative if n == 10 else small
        store = model.restore(directory / f"{n}.safetensors")
        for i, (site, expected) in enumerate(rows[:n]):
            prompt = (f"According to the field log, what is {site} station's radio call sign? "
                      "Answer in a few words.")
            result = model.ask(prompt, store, limit=12)
            print(json.dumps(dict(stage=n, position=i + 1, question=prompt, expected=expected,
                                  correct=score(result["answer"], expected), **result)), flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
