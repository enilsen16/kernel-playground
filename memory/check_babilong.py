"""Compare all prompt IDs with upstream and spot-check eager writes."""
import argparse
import hashlib
import json
from pathlib import Path

from .assets import BASE, ROOT, snapshot
from .babilong import DATA, LIMIT, dataset, split

FIXTURE = ROOT / "qa1-prompts.json"


def digest(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def upstream():
    from fwem.eval import sources
    from fwem.eval.baselines import ask
    from fwem.eval.config import HarnessConfig, baselines
    from fwem.eval.fwem import inputs, POLICIES
    from transformers import AutoTokenizer

    dataset()  # Verify the local download before supplying it to the authors' loader.
    sources.hub_file = lambda repo, filename: DATA
    samples = sources.babilong({("qa1", 16384): 100})
    cfg = HarnessConfig()
    bench = next(b for b in baselines() if b.name == "babilong")
    assert cfg.answer_of(bench) == LIMIT and cfg.write == 4096
    tok = AutoTokenizer.from_pretrained(snapshot(BASE))
    data = {}
    for sample in samples:
        prefix, context = inputs(cfg, tok, POLICIES["fwem"], sample)
        prompt = ask(tok, bench, sample, context)
        data[sample.id] = [digest(prefix), digest(prompt)]
    FIXTURE.write_text(json.dumps(data))
    print(len(data), "upstream input pairs")


def check(path):
    import sys
    sys.path.insert(0, str(ROOT / "upstream"))
    from fwem.eval import benchmarks
    from fwem.eval.sample import Sample
    from .runtime import Memory

    model = Memory()
    expected = json.loads(FIXTURE.read_text())
    records = {r["id"]: r for r in map(json.loads, path.read_text().splitlines())}
    selected = {next(k for k in records if bool(records[k]["fwem"]["reads"]) == read)
                for read in [False, True]}
    rows = dataset()
    assert len(rows) == len(expected) == 100
    for i, row in enumerate(rows):
        sid = f"qa1-16k-{i:03d}"
        prefix, tail = split(model.encode(row["input"].strip()))
        sample = Sample("babilong", sid, sid, row["input"].strip(),
                        row["question"].strip(), [row["target"]], task="qa1")
        text = benchmarks.prompt(sample, model.tok.decode(tail))[1]["content"]
        assert [digest(prefix), digest(model.prompt_ids(text))] == expected[sid]
        if sid in selected:
            store = model.write(prefix)
            for key, state in [("fwem", store), ("no_reads", None)]:
                result = model.ask(text, state, limit=LIMIT)
                assert all(records[sid][key][k] == v for k, v in result.items())
            print(sid, "eager and no-read replay passed")
    print("All 100 input pairs matched")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    if args.check:
        check(args.check)
    else:
        upstream()
