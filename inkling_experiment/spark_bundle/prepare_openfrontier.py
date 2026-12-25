#!/usr/bin/env python3
"""Build disjoint, domain-stratified train / held-out subsets of OpenFrontier-10K (MIT).

Rows become {"id", "question", "gold", "family"} JSONL, where `gold` is the verified
assistant turn (including its <think> trace). Only rows whose prompt + answer fit the
token budget are kept, so distillation sees complete answers instead of truncated traces.

  python prepare_openfrontier.py --tokenizer /path/to/student --train 256 --heldout 64
"""
from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = "aimar00/OpenFrontier-10K"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", type=Path, help="local copy of data/default/train-*.parquet (else downloaded)")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--tokenizer", required=True, help="Inkling tokenizer dir (the student checkpoint)")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--train", type=int, default=256)
    ap.add_argument("--heldout", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=HERE / "data")
    args = ap.parse_args()

    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    path = args.parquet
    if path is None:
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(REPO, "data/default/train-00000-of-00001.parquet", repo_type="dataset",
                                    revision=args.revision))
    rows = pq.read_table(path).to_pylist()
    tok = AutoTokenizer.from_pretrained(args.tokenizer)

    by_domain: dict[str, list[dict]] = collections.defaultdict(list)
    skipped = collections.Counter()
    for row in rows:
        msgs = row["messages"]
        if not row.get("verified") or len(msgs) != 2 or msgs[0]["role"] != "user" or msgs[1]["role"] != "assistant":
            skipped["format"] += 1
            continue
        if len(msgs[0]["content"]) + len(msgs[1]["content"]) > args.max_tokens * 6:  # cheap pre-filter
            skipped["length"] += 1
            continue
        prompt = tok.apply_chat_template([msgs[0]], add_generation_prompt=True, tokenize=False)
        n = len(tok.encode(prompt)) + len(tok.encode(msgs[1]["content"], add_special_tokens=False))
        if n > args.max_tokens:
            skipped["length"] += 1
            continue
        by_domain[row["domain"]].append({"id": row["id"], "question": msgs[0]["content"], "gold": msgs[1]["content"],
                                         "family": row["domain"], "source": row["source"], "model": row["model"],
                                         "difficulty": row["difficulty"], "tokens": n})

    rng = random.Random(args.seed)
    for items in by_domain.values():
        items.sort(key=lambda r: r["id"])
        rng.shuffle(items)

    def take(total: int) -> list[dict]:
        """Round-robin across domains so small domains are represented."""
        picked, domains = [], sorted(by_domain)
        while len(picked) < total and any(by_domain[d] for d in domains):
            for d in domains:
                if by_domain[d] and len(picked) < total:
                    picked.append(by_domain[d].pop())
        return picked

    heldout = take(args.heldout)  # draw held-out first so every domain gets evaluated
    train = take(args.train)
    assert not {r["id"] for r in heldout} & {r["id"] for r in train}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, data in ((f"openfrontier_train{args.train}", train), (f"openfrontier_heldout{args.heldout}", heldout)):
        with (args.out_dir / f"{name}.jsonl").open("w") as fh:
            for r in data:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        dist = collections.Counter(r["family"] for r in data)
        tokens = sorted(r["tokens"] for r in data)
        print(f"{name}: {len(data)} rows, median {tokens[len(tokens) // 2]} tokens, domains {dict(sorted(dist.items()))}")
    print(f"skipped: {dict(skipped)}; eligible remaining: {sum(map(len, by_domain.values()))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
