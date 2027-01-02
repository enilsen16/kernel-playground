#!/usr/bin/env python3
"""Merge results-*.tar.gz archives (from one or more Sparks) into one comparison table.

  python compare_results.py results-spark1.tar.gz results-spark2.tar.gz ... [--out merged/]
"""
from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path

ORDER = ["main", "unpruned", "purge90", "random90", "norouter", "energy90", "freq92_5", "main_1k"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("archives", nargs="+", type=Path, help="results-*.tar.gz files or extracted work/ dirs")
    ap.add_argument("--out", type=Path, default=Path("merged-results"))
    args = ap.parse_args()

    summaries: dict[str, dict] = {}
    for item in args.archives:
        root = args.out / item.name.removesuffix(".tar.gz")
        if item.is_dir():
            root = item
        else:
            root.mkdir(parents=True, exist_ok=True)
            with tarfile.open(item) as tar:
                try:
                    tar.extractall(root, filter="data")  # Python >= 3.12 (and 3.9.17+ backports)
                except TypeError:
                    tar.extractall(root)
        for path in sorted(root.glob("runs/*/summary.json")):
            variant = path.parent.name
            if variant in summaries:
                print(f"note: {variant} appears in more than one archive; using {path}")
            summaries[variant] = json.loads(path.read_text())
    if not summaries:
        raise SystemExit("no runs/*/summary.json found")

    variants = sorted(summaries, key=lambda v: (ORDER.index(v) if v in ORDER else len(ORDER), v))
    sets = sorted({s for v in variants for s in summaries[v]})
    lines = []
    for name in sets:
        lines += [f"\n### {name}\n",
                  "| variant | dense NLL | raw NLL | recovered NLL | gap recovered | dense acc | raw acc | recovered acc | KL raw → rec |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for v in variants:
            e = summaries[v].get(name)
            if not e:
                continue
            d, r, c = e["dense"], e["raw"], e["recovered"]
            frac = e.get("nll_gap_recovered_fraction")
            lines.append(
                f"| {v} | {d['gold_nll_per_token']:.4f} | {r['gold_nll_per_token']:.4f} | {c['gold_nll_per_token']:.4f} | "
                f"{'n/a' if frac is None else f'{frac:.0%}'} | {d['gold_token_accuracy']:.3f} | {r['gold_token_accuracy']:.3f} | "
                f"{c['gold_token_accuracy']:.3f} | {r.get('kl_to_teacher', float('nan')):.4f} → {c.get('kl_to_teacher', float('nan')):.4f} |")
    report = "# Inkling pruning recovery results\n" + "\n".join(lines) + "\n"
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "comparison.md").write_text(report)
    print(report)
    print(f"wrote {args.out / 'comparison.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
