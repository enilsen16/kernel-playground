"""BABILong QA1, Table 19a, 16K. Run from the project root."""
import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

from .assets import ROOT

SHA = "2687478021246215c84060fa7d1f2be0b7058a09d774c169d9d75a56fd6994c0"
DATA = ROOT / "qa1-16k.json"
WINDOW = 8192
LIMIT = 20


def dataset():
    raw = DATA.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Unexpected BABILong dataset revision")
    return json.loads(raw)


def split(ids):
    return ids[:-WINDOW], ids[-WINDOW:]


def run(out, limit):
    from .runtime import Memory, mx, rms, SYSTEM
    sys.path.insert(0, str(ROOT / "upstream"))
    from fwem.eval import benchmarks
    from fwem.eval.sample import Sample

    rows = dataset()
    done = [json.loads(line)["id"] for line in out.read_text().splitlines()] if out.exists() else []
    if done != [f"qa1-16k-{i:03d}" for i in range(len(done))]:
        raise ValueError("Unexpected partial results")
    model = Memory()
    with out.open("a") as f:
        for i in range(len(done), limit):
            row = rows[i]
            sid = f"qa1-16k-{i:03d}"
            sample = Sample(bench="babilong", id=sid, doc=sid, task="qa1",
                            context=row["input"].strip(), question=row["question"].strip(),
                            golds=[row["target"]], meta={"bin": 16384})
            start = perf_counter()
            prefix, tail = split(model.encode(sample.context))
            messages = benchmarks.prompt(sample, model.tok.decode(tail))
            assert messages[0]["content"] == SYSTEM and len(messages) == 2
            ids = model.prompt_ids(messages[1]["content"])
            cache = model.lm.make_cache()
            h = model.text(ids, cache)
            gate = mx.sigmoid(model.linear(rms(h), "reader.gate")).item()
            control_cache = copy.deepcopy(cache)
            result = model._decode(h, cache, (lambda: model.write(prefix)) if prefix else None,
                                   LIMIT, None, None)
            control = (model._decode(h, control_cache, None, LIMIT, None, None)
                       if result["reads"] else result.copy())
            for answer in (result, control):
                answer.update(benchmarks.score(sample, answer["answer"]))
            record = dict(id=sid, question=sample.question, gold=sample.golds[0],
                          evicted=len(prefix), prompt_tokens=len(ids), gate=gate,
                          writes=(len(prefix)+4095)//4096 if result["reads"] else 0,
                          fwem=result, no_reads=control, seconds=perf_counter()-start)
            print(json.dumps(record), file=f, flush=True)
            print(sid, result["score"], control["score"], result["reads"], round(record["seconds"], 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--limit", type=int, default=100, choices=range(1, 101))
    args = parser.parse_args()
    run(args.out, args.limit)
