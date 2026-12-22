from contextlib import redirect_stdout
from io import StringIO
from fractions import Fraction
import re
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from lab.__main__ import evaluate, main
from lab.dataset import (SPLITS, generate, measurements, number, records,
                         rounded, shape_examples, unique, write_rows)


def cli(*args):
    with patch("sys.argv", ["lab", *map(str, args)]), redirect_stdout(StringIO()):
        main()


class Examples(unittest.TestCase):
    def test_math(self):
        rows = list(shape_examples(2, 3, 5, "example"))
        self.assertEqual([x["answer"] for x in rows], ["10", "60", "82"])
        self.assertEqual(rows[0]["group"], next(shape_examples(5, 3, 2, "other"))["group"])
        self.assertEqual(str(rounded(number("-1.235"))), "-1.24")
        for dim in (0, -1, 1.5, False, 65537):
            with self.assertRaises(ValueError):
                list(shape_examples(dim, 3, 5, "bad"))

    def test_prompt_answers(self):
        # Recompute from the rendered questions with rational arithmetic, independent
        # of the generator's CSV parser, Decimal arithmetic and formatting.
        for row in generate(42, 300):
            text = row["prompt"]
            if text.startswith("Multiply"):
                m, k, inner, n = map(int, re.findall(r"[0-9]+", text)[:4])
                self.assertEqual(k, inner)
                if "scalar" in text:
                    value = m * n
                elif "FLOP" in text:
                    value = m * n * (inner + k)
                else:
                    value = m * k * 2 + inner * n * 2 + m * n * 4
            else:
                if "Accelerate" in text:
                    a, b = map(Fraction, re.findall(r"took ([0-9.]+) s", text))
                    value = a / b
                elif "percentage" in text:
                    pair = re.search(r"from ([0-9.]+) to ([0-9.]+)", text)
                    a, b = map(Fraction, pair.groups())
                    value = (b/a - 1) * 100
                else:
                    pair = re.search(r"of ([0-9.]+) products/s .* of ([0-9.]+) W", text)
                    a, b = map(Fraction, pair.groups())
                    value = a / b
                cents = (abs(value)*100 + Fraction(1, 2)) // 1
                value = Fraction(cents if value >= 0 else -cents, 100)
            self.assertEqual(Fraction(row["answer"]), value, text)

    def test_sources(self):
        rows = list(measurements())
        self.assertEqual(len(rows), 42)
        self.assertEqual(next(r["answer"] for r in rows if r["task"] == "throughput_change"
                              and r["group"] == "engines/15"), "39.83")
        for r in rows:
            if r["task"] == "speedup" and "13824" in r["prompt"]:
                self.assertEqual(r["split"], "test")

    def test_dedup_and_conflicts(self):
        row = next(shape_examples(2, 3, 4, "a"))
        merged = unique([row, dict(row, source=["b"])])
        self.assertEqual(merged[0]["source"], ["a", "b"])
        with self.assertRaises(ValueError):
            unique([row, dict(row, answer="123")])

    def test_grading(self):
        refs = list(shape_examples(2, 3, 5, "a"))
        answers = [dict(id=r["id"], answer=x) for r, x in zip(refs, ("1e1", "59"))]
        self.assertEqual([r["status"] for r in evaluate(refs, reversed(answers))],
                         ["correct", "wrong", "missing"])
        for bad in ("NaN", "10 bytes", "10 or 5", "Infinity", True, None, ["10"]):
            self.assertEqual(evaluate(refs, [dict(answers[0], answer=bad)])[0]["status"], "invalid")
        for bad in (answers*2, [dict(id="unknown", answer="0")]):
            with self.assertRaises(ValueError):
                evaluate(refs, bad)


class Pipeline(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root/"data"
        cli("build", self.data)

    def test_replay_and_isolation(self):
        other = self.root/"other"
        cli("build", other)
        self.assertEqual((other/"manifest.json").read_bytes(), (self.data/"manifest.json").read_bytes())
        groups = {}
        refs = list(records(self.data/"references.jsonl"))
        self.assertEqual(len(refs), len({r["id"] for r in refs}))
        for r in refs + list(generate(999, 30)):
            self.assertEqual(groups.setdefault(r["group"], r["split"]), r["split"])
        for split in SPLITS:
            prompts = list(records(self.data/f"{split}.prompts.jsonl"))
            self.assertTrue(all(set(p)=={"id", "prompt", "task"} for p in prompts))
            self.assertEqual([p["id"] for p in prompts], [r["id"] for r in refs if r["split"] == split])
            self.assertEqual(len({r["task"] for r in refs if r["split"] == split}), 6)
        self.assertFalse((self.data/"chat/test.jsonl").exists())
        with self.assertRaises(SystemExit):
            cli("build", self.data)

    def test_baseline_and_incomplete_score(self):
        predictions = self.root/"baseline.jsonl"
        cli("baseline", self.data, predictions)
        output = self.root/"scored"
        cli("score", self.data, predictions, output)
        report = json.loads((output/"report.json").read_text())
        self.assertEqual(report["overall"]["missing"], 0)
        self.assertEqual(len(report["tasks"]), 6)
        self.assertFalse((output/"accepted.jsonl").exists())
        with self.assertRaises(SystemExit):
            cli("score", self.data, predictions, self.root/"wrong", "--split", "test")

    def test_import(self):
        inputs = self.root/"shapes.jsonl"
        write_rows(inputs, [dict(m=7,k=8,n=9)]*2)
        out = self.root/"import"
        cli("build", out, "--count", 0, "--shapes", inputs, "--source", "test", "--license", "CC0")
        manifest = json.loads((out/"manifest.json").read_text())
        self.assertEqual(manifest["duplicates_removed"], 3)
        self.assertEqual(manifest["import"]["license"], "CC0")

    def test_model_and_filter(self):
        data = self.root/"small"
        cli("build", data, "--count", 0)
        preds = self.root/"preds"
        train = [r for r in records(data/"references.jsonl") if r["split"]=="train"]
        with patch("lab.__main__.http.client.HTTPConnection") as conn:
            response = conn.return_value.getresponse.return_value
            response.status = 200
            response.read.side_effect = [json.dumps({"choices":[{"message":{"content":
                r["answer"] if i == 0 else "bad"}}]}) for i, r in enumerate(train)]
            cli("infer", data, preds, "--model", "mock", "--split", "train")
            for call, ref in zip(conn.return_value.request.call_args_list, train):
                self.assertEqual(json.loads(call.args[2])["messages"],
                                 [{"role":"user", "content":ref["prompt"]}])
        result = self.root/"graded"
        cli("score", data, preds, result, "--split", "train")
        accepted = list(records(result/"accepted.jsonl"))
        self.assertEqual(len(accepted), 1)
        self.assertEqual(accepted[0]["messages"][1]["content"], train[0]["answer"])
        (data/"references.jsonl").write_text("")
        with self.assertRaises(SystemExit):
            cli("score", data, preds, self.root/"bad", "--split", "train")
