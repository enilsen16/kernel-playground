"""Local MLX experiment. Run via python -m lab.qwen (see lab/README.md)."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

from .__main__ import checked, score
from .dataset import write_rows
from . import formulas

STEPS = (64, 128, 192)


def train(data, model, out):
    for split in ("train", "valid"):
        list(checked(data, f"chat/{split}.jsonl"))
    out.mkdir(parents=True)
    args = [sys.executable, "-m", "mlx_lm.lora", "--train", "--model", str(model),
            "--data", str(data/"chat"), "--adapter-path", str(out/"checkpoints"),
            "--mask-prompt", "--batch-size", "8", "--num-layers", "12",
            "--max-seq-length", "192", "--learning-rate", "0.00003", "--seed", "42",
            "--iters", str(STEPS[-1]), "--steps-per-report", "8", "--val-batches", "10",
            "--steps-per-eval", str(STEPS[0]), "--save-every", str(STEPS[0])]
    with (out/"train.log").open("x") as log:
        subprocess.run(args, check=True, stdout=log, stderr=subprocess.STDOUT)


def measure(data, model_path, out, split, label, adapter=None, calculator=False):
    from mlx_lm import load
    from mlx_lm.generate import batch_generate

    prompts = list(checked(data, f"{split}.prompts.jsonl"))
    model, tokenizer = load(str(model_path), adapter_path=str(adapter) if adapter else None)
    tokens = [tokenizer.apply_chat_template(
        [{"role": "user", "content": formulas.prompt(row["prompt"]) if calculator else row["prompt"]}], tokenize=True,
        add_generation_prompt=True, enable_thinking=False) for row in prompts]
    response = batch_generate(model, tokenizer, tokens, max_tokens=64 if calculator else 32)
    if len(response.texts) != len(prompts):
        raise ValueError("Incomplete generation")
    path = out/f"{label}-{split}"
    predictions = path.with_suffix(".jsonl")
    def prediction(row, text):
        if calculator:
            return dict(id=row["id"], model=label, expression=text,
                        answer=formulas.answer(text, row["prompt"]))
        return dict(id=row["id"], model=label, answer=text)
    write_rows(predictions, (prediction(r, t) for r, t in zip(prompts, response.texts)))
    print(label, split, flush=True)
    score(SimpleNamespace(directory=data, predictions=predictions, split=split, output=path))
    return json.loads((path/"report.json").read_text())["overall"]["correct"]


def validate(data, model, out, calculator=False):
    measure(data, model, out, "valid", "base", calculator=calculator)
    scores = {}
    for step in STEPS:
        adapter = out/f"step-{step}"
        adapter.mkdir()
        shutil.copy(out/"checkpoints"/"adapter_config.json", adapter)
        shutil.copy(out/"checkpoints"/f"{step:07d}_adapters.safetensors",
                    adapter/"adapters.safetensors")
        scores[step] = measure(data, model, out, "valid", adapter.name, adapter, calculator)
    best = max(STEPS, key=scores.get)  # earliest checkpoint wins ties
    (out/"selection.json").write_text(json.dumps({"selected": best, "valid_correct": scores, "calculator": calculator},
                                                indent=2)+"\n")
    print("Selected step", best)


def test(data, model, out, *, selection_dir=None):
    selection_dir = selection_dir or out
    selection = json.loads((selection_dir/"selection.json").read_text())
    step, calculator = selection["selected"], selection.get("calculator", False)
    adapter = selection_dir/f"step-{step}"
    measure(data, model, out, "test", "base", calculator=calculator)
    measure(data, model, out, "test", adapter.name, adapter, calculator)


if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    parser = argparse.ArgumentParser(description=__doc__)
    stages = {"train": train, "validate": validate, "test": test}
    parser.add_argument("stage", choices=stages)
    parser.add_argument("data", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--calculator", action="store_true", help="Validate expressions with arithmetic tools")
    parser.add_argument("--recheck", type=Path, help="New test output folder for a frozen selection")
    args = parser.parse_args()
    if args.calculator and args.stage != "validate":
        parser.error("Set --calculator at validation only. Test reads the saved setting.")
    if args.recheck:
        if args.stage != "test":
            parser.error("--recheck requires test")
        args.recheck.mkdir(parents=True)
        test(args.data, args.model, args.recheck, selection_dir=args.output)
    elif args.stage == "validate":
        validate(args.data, args.model, args.output, args.calculator)
    else:
        stages[args.stage](args.data, args.model, args.output)
