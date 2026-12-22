"""Prompt-cache helpers for repeated full-context Qwen inference."""
import copy

from . import hard


def _prompt_ids(tokenizer, slots, question):
    messages = [
        dict(role="system", content=hard.SYSTEM),
        dict(role="user", content=hard.prompt(slots, question)),
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
    )


def _common_prefix(left, right):
    size = min(len(left), len(right))
    for index in range(size):
        if left[index] != right[index]:
            return index
    return size


def cached_full_context_answers(model, tokenizer, slots, questions, max_tokens=12):
    """Answer several questions over one context while reusing its KV cache."""
    prompts = [_prompt_ids(tokenizer, slots, question) for question in questions]
    empty = _prompt_ids(tokenizer, slots, "")
    prefix_len = _common_prefix(prompts[0], empty)
    if any(prompt[:prefix_len] != prompts[0][:prefix_len] for prompt in prompts):
        raise ValueError("questions do not share a cacheable context prefix")

    import mlx.core as mx
    from mlx_lm.generate import generate, generate_step
    from mlx_lm.models.cache import make_prompt_cache

    prompt_cache = make_prompt_cache(model)
    for _ in generate_step(
        mx.array(prompts[0][:prefix_len]),
        model,
        max_tokens=0,
        prompt_cache=prompt_cache,
    ):
        pass
    mx.eval([cache.state for cache in prompt_cache])

    answers = []
    for prompt in prompts:
        cache = copy.deepcopy(prompt_cache)
        answers.append(generate(
            model,
            tokenizer,
            prompt[prefix_len:],
            max_tokens=max_tokens,
            prompt_cache=cache,
            verbose=False,
        ))
    return answers
