"""Choose the measured backend for decode-shaped projections."""
import csv, json, sys
from pathlib import Path

def decode_backend(m):
    """Fixed decode choices take priority over calibration and hysteresis."""
    if m < 1:
        raise ValueError("M must be positive")
    if m == 1:
        return "accelerate"
    if m <= 64:
        return "amx2"
    return None


def build_policy(path):
    with Path(path).open() as source:
        rows = list(csv.DictReader(source))
    policy = {}
    for row in rows:
        m = int(row["M"])
        vals = {"accelerate": float(row["accelerate_s"]),
                "gpu": float(row["gpu_s"]),
                "amx2": float(row["amx2_s"])}
        policy[m] = decode_backend(m) or min(vals, key=vals.get), vals
    return policy

def choose(m, policy):
    fixed = decode_backend(m)
    if fixed:
        return fixed
    if m in policy:
        return policy[m][0]
    known = sorted(policy)
    nearest = min(known, key=lambda x: abs(x-m))
    return policy[nearest][0]

if __name__ == "__main__":
    policy = build_policy(sys.argv[1])
    print(json.dumps({str(k): {"choice": v[0], "seconds": v[1]}
                      for k, v in sorted(policy.items())}, indent=2))
    print("dispatch", {m: choose(m, policy) for m in [1, 2, 8, 16, 32, 64, 128]})
