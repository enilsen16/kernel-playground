"""Summarize equal-size products, preserving precision and power distinctions."""
import csv
import itertools
import statistics
import sys
from pathlib import Path

engines = ("cpu", "amx", "gpu", "ane")
path = Path(sys.argv[1])
groups = {}
with path.open() as f:
    for row in csv.DictReader(f):
        key = int(row["round"]), int(row["mask"])
        groups.setdefault(key, []).append({k: float(v) for k, v in row.items()})

if set(groups) != set(itertools.product(range(3), range(16))):
    raise ValueError("expected 3 complete rounds including idle")
summary = {}
for (r, mask), windows in groups.items():
    if [w["window"] for w in windows] != list(range(8)):
        raise ValueError(f"incomplete trial {r}, {mask}")
    for w in windows:
        for bit, engine in enumerate(engines):
            if (w[engine] > 0) != bool(mask & (1 << bit)):
                raise ValueError(f"missing or unexpected {engine} progress in {w}")
        if mask & 8 and w["ane_j"] <= 0:
            raise ValueError(f"no ANE activity in {w}")
    elapsed = sum(w["seconds"] for w in windows)
    def rate(field):
        return sum(w[field] for w in windows) / elapsed
    rates = [rate(e) for e in engines]
    watts = [rate(e + "_j") for e in ("cpu", "gpu", "ane")]
    traffic = (rate("read_B") + rate("write_B")) / 1e9
    total = sum(rates)
    summary.setdefault(mask, []).append([
        *rates, total, *watts, sum(watts), traffic,
        total / sum(watts) if sum(watts) else 0,
    ])

writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["mask", "engines", *[e+"_per_s" for e in engines], "products_per_s",
                 "cpu_W", "gpu_W", "ane_W", "combined_W", "dcs_GB_s",
                 "products_per_J", "min_per_s", "max_per_s", "max_thermal"])
for mask, trials in sorted(summary.items()):
    label = "+".join(e for i, e in enumerate(engines) if mask & (1<<i)) or "idle"
    median = [statistics.median(column) for column in zip(*trials)]
    totals = [t[4] for t in trials]
    thermal = max(w["thermal"] for r in range(3) for w in groups[r, mask])
    writer.writerow([mask, label, *[round(x, 3) for x in median], round(min(totals), 3),
                     round(max(totals), 3), int(thermal)])
