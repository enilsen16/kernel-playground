"""Train on expressions, then grade their values using a small arithmetic interpreter."""
import ast
from fractions import Fraction
import json
from pathlib import Path
import re
import sys

from .__main__ import checked
from .dataset import chat, digest, number, write_rows

SUFFIX = " Reply with just the number, without units or thousands separators."
INSTRUCTION = (" Write only an arithmetic expression using the values in the problem, "
               "parentheses and + - * /. A calculator will evaluate it and handle rounding.")


def prompt(text):
    if not text.endswith(SUFFIX):
        raise ValueError("Unknown prompt format")
    question = text[:-len(SUFFIX)].removesuffix(" Round to two decimals, ties away from zero.")
    return question + INSTRUCTION


def target(row):
    """Label training/validation examples only. No formula lookup during generation."""
    task, text = row["task"], row["prompt"]
    if task == "speedup":
        a, b = re.findall(r"took ([0-9.]+) s", text)
        return f"{a}/{b}"
    if task == "efficiency":
        a, b = re.search(r"of ([0-9.]+) products/s .* of ([0-9.]+) W", text).groups()
        return f"{a}/{b}"
    if task == "throughput_change":
        a, b = re.search(r"from ([0-9.]+) to ([0-9.]+)", text).groups()
        return f"({b}-{a})/{a}*100"
    m, k, _, n = re.findall(r"[0-9]+", text)[:4]
    return {"storage": f"2*({m}*{k}+{k}*{n})+4*{m}*{n}",
            "output_size": f"{m}*{n}", "flops": f"2*{m}*{k}*{n}"}[task]


def calculate(expression):
    text = expression.strip()
    if not 0 < len(text) <= 160 or not re.fullmatch(r"[0-9.()+*/ -]+", text):
        raise ValueError("Invalid expression")

    def visit(node):
        if isinstance(node, ast.Constant):
            return Fraction(ast.get_source_segment(text, node))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -visit(node.operand)
        if isinstance(node, ast.BinOp):
            a, b = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.Div):
                return a / b
        raise ValueError("Unsupported operator")

    return visit(ast.parse(text, mode="eval").body)


def answer(expression, question):
    try:
        value = calculate(expression)
    except (SyntaxError, ValueError, ZeroDivisionError):
        return ""
    if "Round to two decimals" in question:
        cents = (abs(value)*100 + Fraction(1, 2)) // 1
        return ("-" if value < 0 else "") + f"{cents//100}.{cents%100:02d}"
    return str(value.numerator) if value.denominator == 1 else ""


def prepare(data, out):
    (out/"chat").mkdir(parents=True)
    for split in ("train", "valid"):
        examples = []
        for row in checked(data, "references.jsonl"):
            if row["split"] != split:
                continue
            expression = target(row)
            if number(answer(expression, row["prompt"])) != number(row["answer"]):
                raise ValueError(row["id"])
            examples.append(chat(dict(row, prompt=prompt(row["prompt"])), expression))
        write_rows(out/"chat"/f"{split}.jsonl", examples)
    files = {str(p.relative_to(out)): digest(p.read_bytes()) for p in sorted((out/"chat").glob("*"))}
    (out/"manifest.json").write_text(json.dumps(dict(files=files), indent=2)+"\n")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
