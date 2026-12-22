"""Generate local validation fixtures with unmodified upstream FWEM."""
import json
import os
import argparse

from .assets import BASE, FWEM, REVISIONS, ROOT, snapshot
from .capacity import document, facts, question
from .recognition import prompt, trials

OUT = ROOT / "validation"


def cases():
    rows = facts()
    return {"free": question(rows[0][0]), "choice": prompt(next(trials(10, rows)))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", action="store_true", help="reuse reference fixtures")
    args = parser.parse_args()
    os.environ["HF_HOME"] = str(ROOT / "hf")
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from fwem.eval.baselines import chat, encode
    from fwem.eval.config import HarnessConfig
    from fwem.eval.fwem import load, Policy
    from fwem.format import SYSTEM, ENDS
    from fwem.models.store import Store
    from safetensors.torch import save_file, load_file

    OUT.mkdir(exist_ok=True)
    cfg = HarnessConfig(fwem_path=snapshot(FWEM))
    tok, runner = load(cfg, BASE, REVISIONS[BASE])
    model = runner.model
    net = model.backbone
    print(runner.device)
    def save(name, **xs):
        save_file({k: v.float().cpu().contiguous() for k, v in xs.items()}, OUT / (name + ".safetensors"))
        print(name)

    with torch.no_grad():
        blank = model.blank()

        doc = encode(tok, document(facts()[:10]))
        params = dict(scale=model.writer.scale, doc=doc, given=runner.given.tolist())
        shared = load_file(ROOT / "capacity1/10.safetensors")
        shared = Store(**{k: v.to(runner.device) for k, v in shared.items()})
        ends = tuple(encode(tok, t)[0] for t in ENDS)
        def answer(ids, store):
            out, reads, *_ = runner.answer(ids, ends, 12, store, Policy(setting="document", mode="gate"))
            return dict(text=tok.decode(out), reads=reads)
        if args.suite:
            data = load_file(OUT / "update.safetensors")
            store = blank.add(data["dw1"].to(runner.device), data["dw2"].to(runner.device))
            rows = facts()
            suite = [(question(site), call) for site, call in rows[:10]]
            suite += [(prompt(t), t["target"]) for t in trials(10, rows)]
            labels = [encode(tok, t)[0] for t in "ABCD"]
            with (OUT / "suite.jsonl").open("w") as f:
                for q, target in suite:
                    ids = chat(tok, [dict(role="system", content=SYSTEM), dict(role="user", content=q)])
                    h = runner.prefill(ids, net.cache(size=len(ids)+150))
                    result = dict(question=q, target=target, ids=ids, gate=model.reader.logit(h).item())
                    if len(target) == 1 and result["gate"] < 0:
                        scores = net.logits(h)[labels].float()
                        result.update(text="ABCD"[scores.argmax().item()], reads=0, scores=scores.tolist())
                    else:
                        result.update(answer(ids, store))
                    print(json.dumps(result), file=f, flush=True)
                    print(target, result["text"], result["reads"])
            return
        save("init", w1=blank.w1, tokens=model.writer.tokens(blank))
        for name, q in cases().items():
            ids = chat(tok, [dict(role="system", content=SYSTEM), dict(role="user", content=q)])
            layers = {}
            def hook(i):
                def collect(module, inputs, result):
                    layers[str(i)] = result[0].clone()
                return collect
            hooks = [layer.register_forward_hook(hook(i)) for i, layer in enumerate(net.lm.model.layers)]
            cache = net.cache(size=len(ids)+150)
            h = runner.prefill(ids, cache)
            for handle in hooks:
                handle.remove()
            save(name, hidden=h, gate=model.reader.logit(h).reshape(1),
                 token=model.reader(h, shared), logits=net.logits(h), **layers)
            params[name] = dict(ids=ids, shared=answer(ids, shared))
            print(params[name])
        (OUT / "params.json").write_text(json.dumps(params))
        print("write")
        hidden = model.text_states(torch.cat([runner.given, torch.tensor(doc, device=runner.device)]), blank)
        save("states", hidden=hidden)
        delta = model.writer(hidden)
        store = blank.add(*delta)
        save("update", dw1=delta[0], dw2=delta[1])
        for name in cases():
            params[name]["own"] = answer(params[name]["ids"], store)
            print(params[name]["own"])
        (OUT / "params.json").write_text(json.dumps(params))


if __name__ == "__main__":
    main()
