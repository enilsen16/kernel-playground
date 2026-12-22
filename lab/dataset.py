"""Generate numeric questions with reproducible references and source lineage."""
import csv
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("results/four-m1-max/summary.csv", "results/four-optimized/summary.csv",
           "results/m1-max/summary.csv")
SPLITS = ("train", "valid", "test")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def split_for(group):
    # Independent of generation seed and dataset size, including imported shapes.
    # Only three observed GEMM sizes. Hold out each size as a unit.
    if group.startswith("gemm/"):
        return {"3456": "train", "6912": "valid", "13824": "test"}[group.split("/")[1]]
    bucket = int(digest(group.encode())[:8], 16) % 100
    return "train" if bucket < 80 else "valid" if bucket < 90 else "test"


def records(path):
    with path.open(encoding="utf8") as stream:
        for i, line in enumerate(stream, 1):
            item = json.loads(line)
            if not isinstance(item, dict):
                raise ValueError(f"{path} line {i} must be an object")
            yield item


def write_rows(path, rows):
    with path.open("x", encoding="utf8") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False), file=stream)


def number(value):
    if isinstance(value, bool) or not isinstance(value, (str, int, float, Decimal)):
        raise ValueError("expected a number")
    text = str(value).strip()
    if len(text) > 80 or not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,3})?", text):
        raise ValueError("expected a finite number without units")
    return Decimal(text)


def example(task, group, source, question, answer):
    prompt = question + " Reply with just the number, without units or thousands separators."
    return dict(id=digest(normalized(prompt).encode())[:20], task=task, group=group,
                source=source, prompt=prompt, answer=str(number(answer)), split=split_for(group))


def rounded(x):
    return x.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def measurements():
    def table(name, keys):
        result = {}
        with (ROOT / name).open(encoding="utf8") as f:
            for line, row in enumerate(csv.DictReader(f), 2):
                key = tuple(row[k] for k in keys)
                if key in result:
                    raise ValueError(f"duplicate {key} in {name}")
                result[key] = (row, f"{name}#L{line}")
        return result

    before, after = [table(path, ["mask"]) for path in SOURCES[:2]]
    if set(before) != set(after) or len(before) != 16:
        raise ValueError("expected matched four-engine sweeps")
    for mask in range(1, 16):
        a, src_a = before[str(mask),]
        b, src_b = after[str(mask),]
        if a["engines"] != b["engines"]:
            raise ValueError("engine names disagree")
        group = f"engines/{mask}"
        old, new = (number(r["products_per_s"]) for r in (a, b))
        power = number(b["combined_W"])
        if min(old, new, power) <= 0:
            raise ValueError("invalid active measurement")
        intro = f"On the M1 Max, {b['engines'].upper()} processed 1024 × 1024 matrix products."
        yield example("throughput_change", group, [src_a, src_b],
                      f"{intro} Median rates went from {old} to {new} products/s. What was "
                      "the signed percentage change? Round to two decimals, ties away from zero.",
                      rounded(100*(new-old)/old))
        yield example("efficiency", group, [src_b],
                      f"{intro} Divide the median rate of {new} products/s by the median "
                      f"measured power of {power} W. How many products per joule is that? "
                      "Round to two decimals, ties away from zero.", rounded(new/power))

    plans = table(SOURCES[2], ["precision", "n", "method"])
    for (precision, n, method), (row, source) in plans.items():
        base, fast = number(row["accelerate_med_s"]), number(row["med_s"])
        if min(base, fast) <= 0:
            raise ValueError("invalid timing")
        yield example("speedup", f"gemm/{n}", [source],
                      f"For {n} × {n} {precision} matrices on M1 Max, Accelerate took {base} s "
                      f"and the {method} method ({row['plan']}) took {fast} s. What was the "
                      "speedup factor over Accelerate? Round to two decimals, ties away from zero.",
                      rounded(base/fast))


def shape_examples(m, k, n, source):
    dims = (m, k, n)
    if any(type(x) is not int or not 1 <= x <= 65536 for x in dims):
        raise ValueError("shape dimensions must be integers from 1 to 65536")
    # Transposing both operands and swapping them is the same underlying job.
    group = "shape/" + "/".join(map(str, min(dims, dims[::-1])))
    intro = f"Multiply a {m} × {k} matrix by a {k} × {n} matrix."
    for task, question, answer in (
        ("output_size", "How many scalar entries are in the output?", m*n),
        ("flops", "Using the conventional 2 FLOPs per multiply-accumulate, how many FLOPs does dense classical multiplication take?", 2*m*k*n),
        ("storage", "Both inputs use FP16 and the output uses FP32. How many bytes store all three matrices without padding or workspace?", 2*k*(m+n)+4*m*n),
    ):
        yield example(task, group, [source], intro+" "+question, answer)


def generate(seed, count, extra=None):
    yield from measurements()
    rng = random.Random(seed)
    for i in range(count):
        dims = [rng.randint(1, 64) * rng.choice((1, 8, 16, 32)) for _ in range(3)]
        yield from shape_examples(*dims, f"synthetic/v1/{seed}/{i}")
    if extra:
        for i, row in enumerate(records(extra), 1):
            if set(row) != {"m", "k", "n"}:
                raise ValueError(f"expected exactly m,k,n at line {i}")
            yield from shape_examples(row["m"], row["k"], row["n"], f"{extra.name}#L{i}")


def unique(rows):
    seen = {}
    for row in rows:
        prev = seen.get(row["id"])
        if prev:
            if (prev["answer"], prev["group"]) != (row["answer"], row["group"]):
                raise ValueError("conflicting duplicate prompt")
            prev["source"] += row["source"]
        else:
            seen[row["id"]] = row
    return list(seen.values())


def chat(row, answer=None):
    return {"messages": [{"role": "user", "content": row["prompt"]},
                          {"role": "assistant", "content": row["answer"] if answer is None else answer}]}
