"""Ask the locally tuned model a numerical question, with no serving process."""
import argparse
import json
import os
from pathlib import Path

from .formulas import INSTRUCTION, SUFFIX, answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--model", type=Path, default=Path("runs/qwen/model"))
    parser.add_argument("--experiment", type=Path, default=Path("runs/qwen/expression"))
    parser.add_argument("--round", action="store_true", help="Round to two decimals instead of requiring an integer")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    from mlx_lm import load, generate

    config = json.loads((args.experiment/"selection.json").read_text())
    adapter = args.experiment/f"step-{config['selected']}"
    model, tokenizer = load(str(args.model), adapter_path=str(adapter))
    calculator = config.get("calculator", False)
    text = args.question.strip()
    if calculator:
        text += INSTRUCTION
    else:
        text += (" Round to two decimals, ties away from zero." if args.round else "") + SUFFIX
    tokens = tokenizer.apply_chat_template([{"role":"user", "content":text}],
                                           add_generation_prompt=True, enable_thinking=False)
    output = generate(model, tokenizer, prompt=tokens, max_tokens=64 if calculator else 32)
    if calculator:
        print("Model expression", output)
        value = answer(output, "Round to two decimals" if args.round else "")
        if not value:
            parser.error("The expression did not yield a supported numeric answer")
        print("Calculator result", value)
    else:
        print(output)


if __name__ == "__main__":
    main()
