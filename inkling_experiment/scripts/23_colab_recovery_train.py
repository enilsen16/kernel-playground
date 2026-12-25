#!/usr/bin/env python3
"""CUDA/Transformers router-only recovery fine-tuning for Inkling.

This driver is intentionally conservative. It loads a teacher first, caches only
teacher logits for gold-token positions, releases the teacher, then trains the
student. That avoids keeping two full checkpoints resident during optimization.
It supports standard Transformers causal/conditional-generation outputs and
requires a CUDA PyTorch runtime.
"""
from __future__ import annotations

import argparse
import gc
import json
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


def read_examples(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if "question" not in row or "gold" not in row:
                raise ValueError("Each calibration row needs question and gold fields")
            rows.append(row)
            if limit and len(rows) >= limit:
                break
    if not rows:
        raise ValueError(f"No examples found in {path}")
    return rows


def require_cuda(min_memory_gb: float) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required. Select a Colab GPU runtime before running training.")
    props = torch.cuda.get_device_properties(0)
    memory_gb = props.total_memory / 2**30
    print(f"GPU: {props.name}, memory={memory_gb:.1f} GiB")
    if memory_gb < min_memory_gb:
        raise RuntimeError(f"Need at least {min_memory_gb:.1f} GiB GPU memory, found {memory_gb:.1f} GiB")


def load_model(path: str, *, dtype: torch.dtype):
    from transformers import AutoModelForCausalLM, AutoModelForConditionalGeneration

    kwargs = {"trust_remote_code": True, "torch_dtype": dtype, "device_map": "auto"}
    errors = []
    for cls in (AutoModelForCausalLM, AutoModelForConditionalGeneration):
        try:
            model = cls.from_pretrained(path, **kwargs)
            return model
        except Exception as exc:  # retain both errors for a useful failure report
            errors.append(f"{cls.__name__}: {type(exc).__name__}: {exc}")
    raise RuntimeError("Could not load checkpoint:\n" + "\n".join(errors))


def model_device(model: torch.nn.Module) -> torch.device:
    return next(model.parameters()).device


def encode_example(tokenizer, question: str, gold: str, max_length: int):
    # Keep a clear boundary so the gold-token mask is reproducible.
    prompt = question.rstrip() + "\nAnswer:"
    prompt_ids = tokenizer(prompt, add_special_tokens=True, truncation=True, max_length=max_length)["input_ids"]
    gold_ids = tokenizer(" " + str(gold), add_special_tokens=False)["input_ids"]
    ids = (prompt_ids + gold_ids)[:max_length]
    prompt_len = min(len(prompt_ids), len(ids))
    if len(ids) < 2 or prompt_len >= len(ids):
        raise ValueError("Example has no gold token left after truncation")
    return torch.tensor(ids, dtype=torch.long), prompt_len


def forward_logits(model, input_ids: torch.Tensor):
    attention = torch.ones_like(input_ids)
    outputs = model(input_ids=input_ids, attention_mask=attention, use_cache=False)
    logits = getattr(outputs, "logits", None)
    if logits is None:
        raise RuntimeError("Model output has no logits")
    return logits


def selected_positions(ids: torch.Tensor, prompt_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    # Position i predicts token i+1. Gold tokens begin at prompt_len.
    prediction = torch.arange(max(prompt_len - 1, 0), ids.numel() - 1, device=ids.device)
    labels = ids[prediction + 1]
    return prediction, labels


def cache_teacher(model, tokenizer, rows, max_length: int, out_path: Path):
    model.eval()
    device = model_device(model)
    cached = []
    with torch.inference_mode():
        for index, row in enumerate(rows):
            ids, prompt_len = encode_example(tokenizer, row["question"], row["gold"], max_length)
            logits = forward_logits(model, ids.unsqueeze(0).to(device))[0].float().cpu()
            positions, labels = selected_positions(ids, prompt_len)
            cached.append({
                "id": row.get("id", str(index)),
                "input_ids": ids.cpu(),
                "prompt_len": prompt_len,
                "teacher_logits": logits[positions.cpu()].half().cpu(),
                "labels": labels.cpu(),
            })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cached, out_path)
    return cached


def train_student(model, tokenizer, rows, teacher_cache, args):
    model.train()
    trainable = []
    for name, parameter in model.named_parameters():
        parameter.requires_grad = any(pattern in name for pattern in args.trainable_pattern)
        if parameter.requires_grad:
            trainable.append((name, parameter))
    if not trainable:
        raise RuntimeError("No parameters matched --trainable-pattern. Refusing a no-op run.")
    print("Trainable parameters:")
    print("\n".join(f"  {name}: {tuple(param.shape)}" for name, param in trainable))
    optimizer = torch.optim.AdamW([p for _, p in trainable], lr=args.learning_rate, weight_decay=args.weight_decay)
    device = model_device(model)
    rng = random.Random(args.seed)
    logs = []
    for step in range(1, args.steps + 1):
        index = (step - 1) % len(teacher_cache)
        item = teacher_cache[index]
        ids = item["input_ids"].to(device)
        logits = forward_logits(model, ids.unsqueeze(0))[0]
        n = item["labels"].numel()
        prompt_len = int(item["prompt_len"])
        positions = torch.arange(max(prompt_len - 1, 0), ids.numel() - 1, device=device)
        student = logits[positions]
        teacher = item["teacher_logits"].to(device=device, dtype=torch.float32)
        labels = item["labels"].to(device)
        temperature = args.temperature
        kl = F.kl_div(
            F.log_softmax(student.float() / temperature, dim=-1),
            F.softmax(teacher / temperature, dim=-1),
            reduction="batchmean",
        ) * (temperature ** 2)
        ce = F.cross_entropy(student.float(), labels)
        loss = args.kl_weight * kl + args.gold_weight * ce
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip:
            torch.nn.utils.clip_grad_norm_([p for _, p in trainable], args.grad_clip)
        optimizer.step()
        record = {"step": step, "loss": float(loss.detach()), "kl": float(kl.detach()), "ce": float(ce.detach()), "tokens": n}
        logs.append(record)
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            print(json.dumps(record))
        if step % args.save_every == 0 or step == args.steps:
            save_dir = args.output_dir / f"step-{step}"
            save_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(save_dir, safe_serialization=True)
            tokenizer.save_pretrained(save_dir)
    return logs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--student", required=True)
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--teacher-cache", type=Path)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--kl-weight", type=float, default=1.0)
    parser.add_argument("--gold-weight", type=float, default=0.25)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--min-gpu-memory-gb", type=float, default=24.0)
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gradient-checkpointing", action="store_true", help="Enable activation checkpointing when supported")
    parser.add_argument("--trainable-pattern", action="append", default=["mlp.gate.weight", "e_score_correction_bias"])
    args = parser.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    require_cuda(args.min_gpu_memory_gb)
    if args.dtype == "bf16" and not torch.cuda.is_bf16_supported():
        print("bf16 unavailable, using fp16")
        dtype = torch.float16
    else:
        dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    rows = read_examples(args.calibration, args.limit)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.student, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    cache_path = args.teacher_cache or args.output_dir / "teacher-cache.pt"
    if cache_path.exists():
        teacher_cache = torch.load(cache_path, map_location="cpu", weights_only=False)
        print(f"Using teacher cache {cache_path}")
    else:
        teacher = load_model(args.teacher, dtype=dtype)
        teacher_cache = cache_teacher(teacher, tokenizer, rows, args.max_length, cache_path)
        del teacher
        gc.collect()
        torch.cuda.empty_cache()
    student = load_model(args.student, dtype=dtype)
    if args.gradient_checkpointing and hasattr(student, "gradient_checkpointing_enable"):
        student.gradient_checkpointing_enable()
        if hasattr(student.config, "use_cache"):
            student.config.use_cache = False
        print("Enabled gradient checkpointing")
    logs = train_student(student, tokenizer, rows, teacher_cache, args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "training-log.json").write_text(json.dumps({"args": vars(args), "logs": logs}, default=str, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
