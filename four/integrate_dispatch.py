"""Apply the measured backend dispatch rule to longer transformer sequences."""
import csv, sys
from pathlib import Path

if __package__:
    from .dispatch import decode_backend
else:
    from dispatch import decode_backend


rows = list(csv.DictReader(Path(sys.argv[1]).open()))
print("sequence,accelerate_ms,gpu_ms,amx2_ms,selected")
for r in rows:
    vals = {"accelerate": float(r["accelerate_s"]),
            "gpu": float(r["gpu_s"]),
            "amx2": float(r["amx2_s"])}
    choice = decode_backend(int(r["M"])) or min(vals, key=vals.get)
    print(f"{r['M']},{vals['accelerate']*1000:.3f},{vals['gpu']*1000:.3f},"
          f"{vals['amx2']*1000:.3f},{choice}")
