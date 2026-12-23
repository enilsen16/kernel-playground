"""Shape-aware backend dispatch with hysteresis."""
import json
from pathlib import Path

if __package__:
    from .dispatch import decode_backend
else:
    from dispatch import decode_backend


class ShapeDispatcher:
    def __init__(self, policy_path, confidence_pct=10.0):
        self.rows = json.loads(Path(policy_path).read_text())
        self.confidence_pct = confidence_pct
        self.current = None

    def _row(self, family, m, k, n):
        exact = [r for r in self.rows if r["family"] == family and r["M"] == m
                 and r["K"] == k and r["N"] == n]
        if exact:
            return exact[0]
        same = [r for r in self.rows if r["family"] == family]
        if not same:
            raise KeyError(f"No calibration for {family}")
        return min(same, key=lambda r: abs(r["M"] - m))

    def choose(self, family, m, k, n):
        row = self._row(family, m, k, n)
        fixed = decode_backend(m)
        if fixed:
            self.current = fixed
            return fixed
        lat = row["latencies_ms"]
        best = min(lat, key=lat.get)
        if self.current is None:
            self.current = best
        else:
            current_latency = lat.get(self.current, float("inf"))
            improvement = (current_latency / lat[best] - 1.0) * 100
            if improvement >= self.confidence_pct:
                self.current = best
        return self.current

    @staticmethod
    def amx_workers(m):
        """Worker count when AMX is selected, zero for single-token decode."""
        return 0 if decode_backend(m) == "accelerate" else 2

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("policy")
    p.add_argument("--confidence", type=float, default=10.0)
    args = p.parse_args()
    d = ShapeDispatcher(args.policy, args.confidence)
    sequence = [("qkv", 1), ("qkv", 128), ("qkv", 512),
                ("mlp_up", 128), ("mlp_up", 512), ("mlp_up", 128),
                ("mlp_down", 128), ("mlp_down", 512)]
    shapes = {"qkv": (4096, 4096), "mlp_up": (4096, 11008), "mlp_down": (11008, 4096)}
    for family, m in sequence:
        backend = d.choose(family, m, *shapes[family])
        print(family, m, backend, d.amx_workers(m) if backend == "amx2" else 0)
