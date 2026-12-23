"""Create a shape-aware backend lookup table from calibration results."""
import csv, json, sys
from pathlib import Path

rows = list(csv.DictReader(Path(sys.argv[1]).open()))
table = []
for r in rows:
    vals = {"accelerate": float(r["accelerate_s"]),
            "gpu": float(r["gpu_s"]), "amx2": float(r["amx2_s"])}
    order = sorted(vals, key=vals.get)
    best, second = vals[order[0]], vals[order[1]]
    table.append({"family": r["family"], "M": int(r["M"]), "K": int(r["K"]),
                  "N": int(r["N"]), "backend": order[0],
                  "best_ms": round(best * 1000, 3),
                  "margin_pct": round((second / best - 1) * 100, 1),
                  "latencies_ms": {k: round(v * 1000, 3) for k, v in vals.items()}})
Path(sys.argv[2]).write_text(json.dumps(table, indent=2) + "\n")
print("family,M,K,N,backend,best_ms,margin_pct")
for r in table:
    print(f"{r['family']},{r['M']},{r['K']},{r['N']},{r['backend']},{r['best_ms']},{r['margin_pct']}")
