#!/usr/bin/env python3
"""Inkling-2-Mini pruning-recovery experiment (dense teacher -> 90%-expert student).

Stages (each runs in its own process so the dense teacher and the student are never
resident together):

  preflight  load the student, check the load report, run one forward+backward, time it
  teacher    load the dense teacher; cache top-k log-probs for calibration and held-out
             rows and score the dense model on the held-out set
  train      BF16 LoRA on attention projections + full router weights, experts frozen,
             top-k KL distillation (+ gold cross-entropy for question/gold rows)
  eval       held-out gold NLL / token accuracy / KL-to-teacher for the raw and the
             recovered student, plus a summary against the dense teacher
  all        teacher -> train -> eval

Data rows are JSONL with either {"text": ...} (distil every next-token position) or
{"question": ..., "gold": ...} (chat-template prompt; distil and score the gold tokens,
matching the MLX gold-likelihood benchmark used earlier in this project).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Transformers 5.x loads shards on a thread pool; with safetensors 0.8 that can deadlock in
# safetensors' lazy init (seen on macOS). Serial loading is slightly slower but cannot hang.
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
LORA_TARGETS = r".*language_model\.layers\.\d+\..*\.(q_proj|k_proj|v_proj|o_proj)\.(linear|gate_proj)"
ROUTER_SUFFIX = ".mlp.gate.weight"


def is_router(name: str) -> bool:
    return "language_model" in name and name.endswith(ROUTER_SUFFIX)
EXPERT_PARAM = re.compile(r"\.mlp\.experts\.(gate_up_proj|down_proj)$")


# --------------------------------------------------------------------------- utils

def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str) + "\n")
    tmp.replace(path)


def pick_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def peak_gib(device: torch.device) -> float | None:
    if device.type == "cuda":
        return round(torch.cuda.max_memory_allocated() / 2**30, 2)
    if device.type == "mps":
        return round(torch.mps.driver_allocated_memory() / 2**30, 2)
    return None


def environment(device: torch.device) -> dict:
    import transformers

    env = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": str(device),
    }
    try:
        import peft

        env["peft"] = peft.__version__
    except ImportError:
        env["peft"] = None
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        env.update(gpu=props.name, capability=list(torch.cuda.get_device_capability(0)),
                   gpu_memory_gib=round(props.total_memory / 2**30, 1), cuda=torch.version.cuda,
                   bf16=torch.cuda.is_bf16_supported())
    return env


# --------------------------------------------------------------------------- data

def read_rows(paths: Path | list[Path], limit: int | None) -> list[dict]:
    """Read one or more JSONL files; `limit` applies per file. Rows are tagged with their file stem."""
    out, seen = [], set()
    for path in [paths] if isinstance(paths, Path) else paths:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        for i, row in enumerate(rows):
            if "text" not in row and not ("question" in row and "gold" in row):
                raise SystemExit(f"{path}:{i + 1}: rows need 'text' or 'question'+'gold'")
            row.setdefault("id", f"{path.stem}-{i}")
            row["_set"] = path.stem
            if row["id"] in seen:
                raise SystemExit(f"duplicate row id {row['id']} across data files")
            seen.add(row["id"])
        out.extend(rows[:limit] if limit else rows)
    return out


ENCODING = "chat-v2"  # bump when encode() changes; cached teacher logits are tied to it
THINK = re.compile(r"^\s*<think>(.*?)</think>\s*(.*)$", re.S)


def chat_messages(row: dict) -> tuple[list[dict], dict]:
    """User/assistant messages in Inkling's own format. The template's generation prompt is empty
    (the model emits <|message_model|> itself), so the gold answer must be rendered as an assistant
    turn. <think> traces become reasoning_content; rows without one use thinking effort 0."""
    gold = str(row["gold"])
    m = THINK.match(gold)
    assistant = ({"role": "assistant", "reasoning_content": m.group(1).strip(), "content": m.group(2).strip()}
                 if m else {"role": "assistant", "content": gold})
    effort = {"reasoning_effort": None if m else 0.0}  # None = template default (0.9)
    return [{"role": "user", "content": str(row["question"])}, assistant], effort


def encode(tokenizer, row: dict, max_length: int) -> tuple[list[int], int, bool]:
    """Return (ids, first_target_index, is_gold). Positions >= first_target are predicted."""
    if "question" in row:
        messages, effort = chat_messages(row)
        prompt_text = tokenizer.apply_chat_template(messages[:1], tokenize=False, **effort)
        full_text = tokenizer.apply_chat_template(messages, tokenize=False, **effort)
        if not full_text.startswith(prompt_text):
            raise SystemExit(f"chat template prompt is not a prefix of the full render for {row['id']}")
        prompt = tokenizer.encode(prompt_text, add_special_tokens=False)
        answer = tokenizer.encode(full_text[len(prompt_text):], add_special_tokens=False)
        if tokenizer.encode(full_text, add_special_tokens=False) != prompt + answer:
            raise SystemExit(f"prompt/answer token boundary is not stable for {row['id']}")
        if not answer:
            raise SystemExit(f"empty gold answer for {row['id']}")
        prompt = prompt[-(max_length // 2):] if len(prompt) > max_length // 2 else prompt  # very long prompts: keep the end
        answer = answer[: max_length - len(prompt)]  # long answers: keep the beginning
        return prompt + answer, len(prompt), True
    ids = tokenizer.encode(str(row["text"]))[:max_length]
    return ids, 1, False


# --------------------------------------------------------------------------- model

def load_tokenizer(path: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path)


def load_model(path: str, device: torch.device, *, strict: bool = True):
    from transformers import AutoModelForImageTextToText

    started = time.time()
    model, info = AutoModelForImageTextToText.from_pretrained(
        path, dtype=torch.bfloat16, device_map={"": str(device)}, output_loading_info=True)
    report = {k: sorted(v) if isinstance(v, (set, list)) else str(v) for k, v in info.items()}
    report["seconds"] = round(time.time() - started, 1)
    bad = [k for k in report.get("missing_keys", []) if "language_model" in k or "lm_head" in k]
    bad += [str(k) for k in report.get("mismatched_keys", [])]
    if bad and strict:
        raise SystemExit("checkpoint did not load cleanly:\n  " + "\n  ".join(map(str, bad[:40])))
    model.config.use_cache = False
    return model, report


def logits_for(model, ids: torch.Tensor) -> torch.Tensor:
    out = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
    return out.logits[0]


def expert_fingerprint(model) -> dict[str, list[float]]:
    """Cheap exact-change detector for frozen experts (integer sum of raw bf16 bits + float norm)."""
    prints = {}
    with torch.no_grad():
        for name, p in model.named_parameters():
            if EXPERT_PARAM.search(name):
                bits = p.detach().view(torch.int16).to(torch.int64)
                weights = torch.arange(1, bits.shape[-1] + 1, device=bits.device, dtype=torch.int64)
                key = name.replace("base_model.model.", "")  # same key before and after PEFT wrapping
                prints[key] = [int(bits.sum()), int((bits * weights).sum()), float(p.detach().float().norm())]
    return prints


def attach_trainables(model, rank: int, alpha: int, dropout: float, train_router: bool):
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout, target_modules=LORA_TARGETS,
                        bias="none")
    model = get_peft_model(model, config)
    router = []
    for name, p in model.named_parameters():
        if train_router and is_router(name):
            p.requires_grad_(True)
            router.append((name, p))
    lora = [(n, p) for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
    if not lora:
        raise SystemExit("no LoRA modules matched; the attention module names have changed")
    leaked = [n for n, p in model.named_parameters() if p.requires_grad and EXPERT_PARAM.search(n)]
    if leaked:
        raise SystemExit(f"experts must stay frozen, but these are trainable: {leaked[:4]}")
    return model, lora, router


def router_state(router) -> dict[str, torch.Tensor]:
    return {n.replace("base_model.model.", ""): p.detach().float().cpu().contiguous() for n, p in router}


def load_recovered(student: str, run_dir: Path, device: torch.device):
    from peft import PeftModel
    from safetensors.torch import load_file

    model, report = load_model(student, device)
    final = run_dir / "train" / "final"
    model = PeftModel.from_pretrained(model, str(final / "adapter"))
    router_file = final / "router.safetensors"
    if router_file.exists():
        saved = load_file(str(router_file))
        params = dict(model.named_parameters())
        for name, value in saved.items():
            target = params.get("base_model.model." + name, params.get(name))
            if target is None:
                raise SystemExit(f"router tensor {name} not found in model")
            with torch.no_grad():
                target.copy_(value.to(target.dtype))
    model.eval()
    return model, report


# --------------------------------------------------------------------------- losses / scoring

def topk_kl(student_logits: torch.Tensor, t_logp: torch.Tensor, t_idx: torch.Tensor) -> torch.Tensor:
    """KL(teacher || student) on the teacher's top-k support plus a lumped tail bucket."""
    s_logp_full = F.log_softmax(student_logits.float(), dim=-1)
    s_logp = s_logp_full.gather(-1, t_idx)
    t_logp = t_logp.float()
    t_p = t_logp.exp()
    head = (t_p * (t_logp - s_logp)).sum(-1)
    t_tail = (1 - t_p.sum(-1)).clamp_min(1e-8)
    s_tail = (1 - s_logp.exp().sum(-1)).clamp_min(1e-8)
    return (head + t_tail * (t_tail.log() - s_tail.log())).mean()


@torch.no_grad()
def score_rows(model, tokenizer, rows, device, max_length, teacher_cache=None, topk=0):
    """Gold NLL / token accuracy for question rows; optionally KL to cached teacher and top-k capture."""
    model.eval()
    per_row, captured = [], []
    for i, row in enumerate(rows):
        ids, start, gold = encode(tokenizer, row, max_length)
        x = torch.tensor([ids], device=device)
        logits = logits_for(model, x)
        pos = torch.arange(start - 1, len(ids) - 1, device=device)
        sel = logits[pos].float()
        labels = x[0, pos + 1]
        logp = F.log_softmax(sel, dim=-1)
        record = {"id": row["id"], "set": row.get("_set"), "family": row.get("family"), "tokens": int(pos.numel())}
        if gold:
            nll = -logp.gather(-1, labels[:, None]).squeeze(-1)
            record.update(nll_sum=float(nll.sum()), correct=int((sel.argmax(-1) == labels).sum()),
                          exact=bool((sel.argmax(-1) == labels).all()))
        if teacher_cache is not None:
            t = teacher_cache[row["id"]]
            record["kl"] = float(topk_kl(sel, t["logp"].to(device), t["idx"].to(device)))
        if topk:
            values, idx = logp.topk(topk, dim=-1)
            captured.append((row["id"], {"ids": ids, "start": start, "gold": gold,
                                         "logp": values.half().cpu(), "idx": idx.int().cpu()}))
        per_row.append(record)
        if (i + 1) % 16 == 0:
            log(f"  scored {i + 1}/{len(rows)}")
    return per_row, dict(captured)


def summarize_sets(per_row: list[dict]) -> dict:
    sets = sorted({r.get("set") for r in per_row})
    return {name: summarize([r for r in per_row if r.get("set") == name]) for name in sets}


def summarize(per_row: list[dict]) -> dict:
    gold = [r for r in per_row if "nll_sum" in r]
    out: dict[str, Any] = {"rows": len(per_row)}
    if gold:
        tokens = sum(r["tokens"] for r in gold)
        out.update(gold_rows=len(gold), gold_tokens=tokens,
                   gold_nll_per_token=sum(r["nll_sum"] for r in gold) / tokens,
                   gold_token_accuracy=sum(r["correct"] for r in gold) / tokens,
                   gold_exact_match=sum(r["exact"] for r in gold) / len(gold))
        families = sorted({r["family"] for r in gold if r.get("family")})
        if families:
            out["by_family"] = {}
            for fam in families:
                rs = [r for r in gold if r["family"] == fam]
                t = sum(r["tokens"] for r in rs)
                out["by_family"][fam] = {"rows": len(rs), "nll_per_token": sum(r["nll_sum"] for r in rs) / t,
                                         "token_accuracy": sum(r["correct"] for r in rs) / t}
    kls = [r["kl"] for r in per_row if "kl" in r]
    if kls:
        out["kl_to_teacher"] = sum(kls) / len(kls)
    return out


# --------------------------------------------------------------------------- stages

def stage_preflight(args) -> int:
    device = pick_device(args.device)
    report: dict[str, Any] = {"stage": "preflight", "status": "failed", "env": environment(device)}
    out = args.run_dir / "preflight.json"
    try:
        log(f"env: {json.dumps(report['env'])}")
        tokenizer = load_tokenizer(args.student)
        model, load_report = load_model(args.student, device)
        report["load"] = {k: (v[:20] if isinstance(v, list) else v) for k, v in load_report.items()}
        cfg = model.config.get_text_config()
        routers = [(n, tuple(p.shape)) for n, p in model.named_parameters() if is_router(n)]
        report["model"] = {"n_routed_experts": cfg.n_routed_experts, "top_k": cfg.num_experts_per_tok,
                           "router_shapes": sorted(set(s for _, s in routers)), "routers": len(routers)}
        if any(s[0] != cfg.n_routed_experts for _, s in routers):
            raise SystemExit("router rows do not match n_routed_experts")
        log(f"loaded in {load_report['seconds']}s; experts/layer={cfg.n_routed_experts}; peak={peak_gib(device)} GiB")

        row = read_rows(args.heldout[0], 1)[0]
        ids, start, _ = encode(tokenizer, row, args.max_length)
        x = torch.tensor([ids], device=device)
        with torch.no_grad():
            sync(device); t0 = time.time()
            logits = logits_for(model, x)
            sync(device)
        report["forward"] = {"tokens": len(ids), "seconds": round(time.time() - t0, 2),
                             "logits_shape": list(logits.shape),
                             "finite": bool(torch.isfinite(logits).all())}
        if not report["forward"]["finite"]:
            raise SystemExit("non-finite logits")
        greedy = tokenizer.decode(logits[start - 1:].argmax(-1)[:16].tolist())
        report["forward"]["greedy_continuation"] = greedy
        log(f"forward ok: {report['forward']}")

        if args.gradient_checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model, lora, router = attach_trainables(model, args.lora_rank, args.lora_alpha, 0.0, not args.no_router)
        report["trainable"] = {"lora_tensors": len(lora), "lora_params": sum(p.numel() for _, p in lora),
                               "router_tensors": len(router), "router_params": sum(p.numel() for _, p in router)}
        model.train()
        sync(device); t0 = time.time()
        logits = logits_for(model, x)
        pos = torch.arange(start - 1, len(ids) - 1, device=device)
        loss = F.cross_entropy(logits[pos].float(), x[0, pos + 1])
        loss.backward()
        sync(device)
        grads = {"lora": sum(int(p.grad is not None and bool(p.grad.abs().sum() > 0)) for _, p in lora),
                 "router": sum(int(p.grad is not None and bool(p.grad.abs().sum() > 0)) for _, p in router)}
        report["backward"] = {"seconds": round(time.time() - t0, 2), "loss": loss.item(),
                              "tensors_with_grad": grads, "peak_gib": peak_gib(device)}
        if grads["lora"] == 0:
            raise SystemExit("backward produced no LoRA gradients")
        if router and grads["router"] == 0:
            raise SystemExit("backward produced no router gradients")
        log(f"backward ok: {report['backward']}")

        # One full-length training step: the short row above says nothing about real step time or peak memory.
        model.zero_grad(set_to_none=True)
        rows = read_rows(args.calibration, None) + read_rows(args.heldout, None)
        long_ids, long_start, _ = max((encode(tokenizer, r, args.max_length) for r in rows), key=lambda e: len(e[0]))
        x = torch.tensor([long_ids], device=device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        sync(device); t0 = time.time()
        logits = logits_for(model, x)
        pos = torch.arange(long_start - 1, len(long_ids) - 1, device=device)
        loss = F.cross_entropy(logits[pos].float(), x[0, pos + 1])
        loss.backward()
        sync(device)
        report["long_step"] = {"tokens": len(long_ids), "seconds": round(time.time() - t0, 2),
                               "loss": loss.item(), "peak_gib": peak_gib(device)}
        del logits, loss
        log(f"full-length step ok: {report['long_step']}")
        report["status"] = "ok"
    finally:
        write_json(out, report)
        log(f"wrote {out} (status={report['status']})")
    return 0


def load_teacher_cache(teacher_dir: Path) -> dict:
    cache = torch.load(teacher_dir / "teacher_cache.pt", weights_only=False)
    if cache.get("encoding") != ENCODING:
        raise SystemExit(f"{teacher_dir}/teacher_cache.pt uses encoding {cache.get('encoding')!r}, expected "
                         f"{ENCODING!r}; rerun the teacher stage with --force")
    return cache


def stage_teacher(args) -> int:
    """Cache teacher top-k for every requested row. Incremental: rows already cached are skipped,
    so variants with extra training data only pay for their new rows."""
    device = pick_device(args.device)
    cache_path = args.teacher_dir / "teacher_cache.pt"
    cache = {"topk": args.topk, "max_length": args.max_length, "encoding": ENCODING, "calibration": {}, "heldout": {}}
    if cache_path.exists() and not args.force:
        cache = torch.load(cache_path, weights_only=False)
        if cache.get("encoding") != ENCODING:
            raise SystemExit(f"{cache_path} was built with encoding {cache.get('encoding')!r}, this script uses "
                             f"{ENCODING!r}; delete it or pass --force")
        if cache["topk"] != args.topk or cache.get("max_length", args.max_length) != args.max_length:
            raise SystemExit(f"existing cache uses topk={cache['topk']} max_length={cache.get('max_length')}; "
                             "pass the same values or --force to rebuild")
    calib = [r for r in read_rows(args.calibration, args.limit) if r["id"] not in cache["calibration"]]
    heldout = read_rows(args.heldout, args.limit)
    held_missing = [r for r in heldout if r["id"] not in cache["heldout"]]
    if not calib and not held_missing:
        log(f"{cache_path}: all {len(cache['calibration'])} calibration + {len(cache['heldout'])} held-out rows cached")
        return 0
    tokenizer = load_tokenizer(args.student)  # the student keeps the release tokenizer verbatim
    model, load_report = load_model(args.teacher, device)
    log(f"teacher loaded in {load_report['seconds']}s; peak={peak_gib(device)} GiB")
    if calib:
        log(f"caching teacher top-{args.topk} on {len(calib)} new calibration rows")
        _, new = score_rows(model, tokenizer, calib, device, args.max_length, topk=args.topk)
        cache["calibration"].update(new)
        torch.save(cache, cache_path)  # checkpoint before the held-out pass
    if held_missing:
        log(f"scoring dense teacher on {len(heldout)} held-out rows")
        held_rows, held_cache = score_rows(model, tokenizer, heldout, device, args.max_length, topk=args.topk)
        cache["heldout"].update(held_cache)
        write_json(args.teacher_dir / "eval_dense.json", {"model": args.teacher, "summary": summarize_sets(held_rows),
                                                          "rows": held_rows})
        log(f"dense held-out: {json.dumps(summarize_sets(held_rows))}")
    torch.save(cache, cache_path)
    log(f"{cache_path}: {len(cache['calibration'])} calibration + {len(cache['heldout'])} held-out rows cached")
    return 0


def stage_train(args) -> int:
    device = pick_device(args.device)
    random.seed(args.seed); torch.manual_seed(args.seed)
    cache = load_teacher_cache(args.teacher_dir)
    calib = [r for r in read_rows(args.calibration, args.limit) if r["id"] in cache["calibration"]]
    train_dir = args.run_dir / "train"
    train_dir.mkdir(parents=True, exist_ok=True)

    model, load_report = load_model(args.student, device)
    log(f"student loaded in {load_report['seconds']}s; peak={peak_gib(device)} GiB")
    before = expert_fingerprint(model)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model, lora, router = attach_trainables(model, args.lora_rank, args.lora_alpha, args.lora_dropout,
                                            not args.no_router)
    groups = [{"params": [p for _, p in lora], "lr": args.lr}]
    if router:
        groups.append({"params": [p for _, p in router], "lr": args.router_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=0.0, betas=(0.9, 0.99))
    total_updates = math.ceil(len(calib) * args.epochs / args.grad_accum)
    warmup = max(1, int(0.1 * total_updates))
    base_lrs = [g["lr"] for g in optimizer.param_groups]

    def set_lr(update: int) -> None:
        scale = update / warmup if update < warmup else 0.5 * (1 + math.cos(math.pi * (update - warmup) / max(1, total_updates - warmup)))
        for g, lr in zip(optimizer.param_groups, base_lrs):
            g["lr"] = lr * max(scale, 0.05)

    update, history = 0, []
    resume = sorted(train_dir.glob("ckpt-*"), key=lambda p: int(p.name.split("-")[1]))
    if resume and not args.force:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        ck = resume[-1]
        set_peft_model_state_dict(model, load_file(str(ck / "adapter" / "adapter_model.safetensors")))
        if router:
            saved = load_file(str(ck / "router.safetensors"))
            with torch.no_grad():
                for n, p in router:
                    p.copy_(saved[n.replace("base_model.model.", "")].to(p.dtype))
        optimizer.load_state_dict(torch.load(ck / "optimizer.pt", weights_only=False))
        state = json.loads((ck / "state.json").read_text())
        update, history = state["update"], state["history"]
        log(f"resumed from {ck} at update {update}")

    order = [i for _ in range(args.epochs) for i in random.Random(args.seed).sample(range(len(calib)), len(calib))]
    model.train()
    t_start, micro = time.time(), update * args.grad_accum
    optimizer.zero_grad(set_to_none=True)
    acc = {"loss": 0.0, "kl": 0.0, "ce": 0.0, "n": 0}
    while micro < len(order):
        row = calib[order[micro]]
        t = cache["calibration"][row["id"]]
        x = torch.tensor([t["ids"]], device=device)
        pos = torch.arange(t["start"] - 1, len(t["ids"]) - 1, device=device)
        logits = logits_for(model, x)[pos]
        kl = topk_kl(logits, t["logp"].to(device), t["idx"].long().to(device))
        ce = F.cross_entropy(logits.float(), x[0, pos + 1]) if t["gold"] else torch.zeros((), device=device)
        loss = args.kl_weight * kl + args.gold_weight * ce
        (loss / args.grad_accum).backward()
        acc["loss"] += float(loss); acc["kl"] += float(kl); acc["ce"] += float(ce); acc["n"] += 1
        micro += 1
        if micro % args.grad_accum == 0 or micro == len(order):
            set_lr(update)
            norm = torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], args.grad_clip)
            optimizer.step(); optimizer.zero_grad(set_to_none=True)
            update += 1
            rec = {"update": update, "micro": micro, **{k: acc[k] / acc["n"] for k in ("loss", "kl", "ce")},
                   "grad_norm": float(norm), "lr": optimizer.param_groups[0]["lr"],
                   "elapsed_s": round(time.time() - t_start, 1), "peak_gib": peak_gib(device)}
            history.append(rec)
            acc = {"loss": 0.0, "kl": 0.0, "ce": 0.0, "n": 0}
            if update == 1 or update % args.log_every == 0 or micro == len(order):
                log(json.dumps(rec))
            if not math.isfinite(rec["loss"]):
                raise SystemExit("loss became non-finite")
            if update % args.save_every == 0 and micro < len(order):
                save_checkpoint(model, router, optimizer, train_dir / f"ckpt-{update}", update, history)

    after = expert_fingerprint(model)
    if set(before) != set(after):
        raise SystemExit("expert fingerprint keys differ before/after training; cannot verify experts")
    changed = [n for n in before if before[n] != after[n]]
    final = train_dir / "final"
    save_checkpoint(model, router, None, final, update, history)
    write_json(train_dir / "train_log.json", {"args": vars(args), "updates": update, "history": history,
                                              "experts_checked": len(before), "experts_changed": changed})
    if changed:
        raise SystemExit(f"frozen experts changed during training: {changed[:4]}")
    log(f"training done: {update} updates, {len(before)} expert tensors verified unchanged")
    return 0


def save_checkpoint(model, router, optimizer, path: Path, update: int, history: list) -> None:
    from safetensors.torch import save_file

    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(path / "adapter"))
    if router:
        save_file(router_state(router), str(path / "router.safetensors"))
    if optimizer is not None:
        torch.save(optimizer.state_dict(), path / "optimizer.pt")
    write_json(path / "state.json", {"update": update, "history": history})
    log(f"saved {path}")


def stage_eval(args) -> int:
    device = pick_device(args.device)
    cache = load_teacher_cache(args.teacher_dir)["heldout"]
    tokenizer = load_tokenizer(args.student)
    heldout = read_rows(args.heldout, args.limit)
    results = {}
    model, _ = load_recovered(args.student, args.run_dir, device)
    log("scoring recovered student")
    rows, _ = score_rows(model, tokenizer, heldout, device, args.max_length, teacher_cache=cache)
    results["recovered"] = {"summary": summarize_sets(rows), "rows": rows}
    log("scoring raw student (adapter disabled, original router)")
    with model.disable_adapter():
        # disable_adapter only bypasses LoRA; restore the original router weights explicitly
        from safetensors import safe_open

        params = dict(model.named_parameters())
        trained = {n: p.detach().clone() for n, p in params.items() if is_router(n)}
        index = json.loads((Path(args.student) / "model.safetensors.index.json").read_text())["weight_map"]
        with torch.no_grad():
            for n, p in params.items():
                if is_router(n):
                    layer = re.search(r"layers\.(\d+)\.", n).group(1)
                    key = f"model.llm.layers.{layer}.mlp.gate.weight"
                    with safe_open(str(Path(args.student) / index[key]), "pt") as h:
                        p.copy_(h.get_tensor(key).to(p.dtype))
        rows, _ = score_rows(model, tokenizer, heldout, device, args.max_length, teacher_cache=cache)
        results["raw"] = {"summary": summarize_sets(rows), "rows": rows}
        with torch.no_grad():
            for n, value in trained.items():
                params[n].copy_(value)
    dense = json.loads((args.teacher_dir / "eval_dense.json").read_text())["summary"]
    summary = {}
    for name in dense:
        d, r, c = dense[name], results["raw"]["summary"][name], results["recovered"]["summary"][name]
        entry = {"dense": d, "raw": r, "recovered": c}
        if "gold_nll_per_token" in d:
            gap = r["gold_nll_per_token"] - d["gold_nll_per_token"]
            entry["nll_gap_recovered_fraction"] = (r["gold_nll_per_token"] - c["gold_nll_per_token"]) / gap if gap > 0 else None
        summary[name] = entry
    write_json(args.run_dir / "eval_student.json", results)
    write_json(args.run_dir / "summary.json", summary)
    keys = ("gold_nll_per_token", "gold_token_accuracy", "kl_to_teacher")
    for name, entry in summary.items():
        log(f"summary[{name}]: " + json.dumps({m: {k: entry[m].get(k) for k in keys} for m in ("dense", "raw", "recovered")}
                                               | {"nll_gap_recovered_fraction": entry.get("nll_gap_recovered_fraction")}))
    return 0


# --------------------------------------------------------------------------- cli

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["preflight", "teacher", "train", "eval", "all"])
    ap.add_argument("--student", required=True, help="sliced student checkpoint dir")
    ap.add_argument("--teacher", help="dense checkpoint; default: the source recorded in the student's pruning_manifest.json")
    ap.add_argument("--calibration", type=Path, action="append",
                    help="training JSONL (repeatable); default: calibration_mixed64 + openfrontier_train256")
    ap.add_argument("--heldout", type=Path, action="append",
                    help="held-out JSONL (repeatable); default: heldout_mixed_likelihood64 + openfrontier_heldout64")
    ap.add_argument("--run-dir", type=Path, default=HERE / "runs" / "frequency90")
    ap.add_argument("--teacher-dir", type=Path,
                    help="where the teacher cache + dense scores live (default: --run-dir). Share it across variants.")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, help="use only the first N rows of each file (smoke tests)")
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--router-lr", type=float, default=1e-5)
    ap.add_argument("--no-router", action="store_true", help="train LoRA only, keep the router frozen")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.0)
    ap.add_argument("--kl-weight", type=float, default=1.0)
    ap.add_argument("--gold-weight", type=float, default=0.25)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing", action="store_false")
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--log-every", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="rebuild teacher cache / ignore train checkpoints")
    args = ap.parse_args()
    if args.teacher is None:
        manifest = Path(args.student) / "pruning_manifest.json"
        args.teacher = json.loads(manifest.read_text())["source_path"] if manifest.exists() else "thinkingmachines/Inkling-2-Mini"
    data = HERE / "data"
    args.calibration = args.calibration or [data / "calibration_mixed64.jsonl", data / "openfrontier_train256.jsonl"]
    args.heldout = args.heldout or [data / "heldout_mixed_likelihood64.jsonl", data / "openfrontier_heldout64.jsonl"]
    args.teacher_dir = args.teacher_dir or args.run_dir
    args.run_dir.mkdir(parents=True, exist_ok=True)
    args.teacher_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    if args.stage == "all":
        passthrough = [a for a in sys.argv[1:] if a != "all"]
        for stage in ("teacher", "train", "eval"):
            log(f"=== stage {stage} ===")
            code = subprocess.call([sys.executable, __file__, stage, *passthrough])
            if code:
                return code
        return 0
    return {"preflight": stage_preflight, "teacher": stage_teacher, "train": stage_train, "eval": stage_eval}[args.stage](args)


if __name__ == "__main__":
    raise SystemExit(main())
