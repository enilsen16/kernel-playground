"""Benchmark cached and uncached full-context inference on Apple silicon."""
import argparse
import copy
import json
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate, generate_step
from mlx_lm.models.cache import make_prompt_cache

from . import hard
from .fast import _common_prefix, _prompt_ids


def benchmark(data, model_path, adapter_path, repeats=1):
    logs = [row for row in json.loads(Path(data).read_text())
            if row["split"] == "validation"]
    selected = [next(row for row in logs if row["length"] == length)
                for length in (512, 1024, 2048)]
    model, tokenizer = load(str(model_path), adapter_path=str(adapter_path))

    warm_log = selected[0]
    warm_slots = hard.canonicalize(warm_log["text"])
    warm_prompt = _prompt_ids(tokenizer, warm_slots,
                              warm_log["questions"][0]["question"])
    generate(model, tokenizer, warm_prompt, max_tokens=12, verbose=False)

    results = []
    for log in selected:
        slots = hard.canonicalize(log["text"])
        questions = [row["question"] for row in log["questions"]]
        prompts = [_prompt_ids(tokenizer, slots, question)
                   for question in questions]
        empty = _prompt_ids(tokenizer, slots, "")
        prefix_len = _common_prefix(prompts[0], empty)

        # Prefill the shared context once, then clone it for each question.
        cache = make_prompt_cache(model)
        started = time.perf_counter()
        for _ in generate_step(mx.array(prompts[0][:prefix_len]), model,
                               max_tokens=0, prompt_cache=cache):
            pass
        mx.eval([item.state for item in cache])
        prefill_seconds = time.perf_counter() - started

        uncached_times = []
        cached_times = []
        cached_answers = []
        for _ in range(repeats):
            for prompt in prompts:
                started = time.perf_counter()
                generate(model, tokenizer, prompt, max_tokens=12, verbose=False)
                uncached_times.append(time.perf_counter() - started)
            for prompt in prompts:
                started = time.perf_counter()
                answer = generate(
                    model, tokenizer, prompt[prefix_len:], max_tokens=12,
                    prompt_cache=copy.deepcopy(cache), verbose=False,
                )
                cached_times.append(time.perf_counter() - started)
                cached_answers.append(answer)

        uncached_total = sum(uncached_times) / repeats
        cached_followup = sum(cached_times) / repeats
        cached_total = prefill_seconds + cached_followup
        results.append(dict(
            log_length=log["length"],
            prompt_tokens=len(prompts[0]),
            cache_prefix_tokens=prefix_len,
            questions=len(prompts),
            uncached_avg_s=sum(uncached_times) / len(uncached_times),
            uncached_total_s=uncached_total,
            cached_prefill_s=prefill_seconds,
            cached_followup_avg_s=sum(cached_times) / len(cached_times),
            cached_followup_total_s=cached_followup,
            cached_total_s=cached_total,
            speedup_followup=(sum(uncached_times) / len(uncached_times)) /
            (sum(cached_times) / len(cached_times)),
            speedup_session=uncached_total / cached_total,
            answers_ok=sum(
                question["gold"].lower() in answer.lower()
                for question, answer in zip(log["questions"], cached_answers)
            ),
        ))
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args(argv)
    result = benchmark(args.data, args.model, args.adapter, args.repeats)
    text = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
