"""Deterministic fixed-budget slot selection policies."""
import math
import re
from collections import Counter

FACT_LIKE = re.compile(r"\b\d{5}\b|\bcode\b|\bstatus\b", re.IGNORECASE)
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
    "is", "it", "of", "on", "or", "the", "to", "what", "which", "who",
}


def words(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


def fit_lines(lines, budget, count_tokens):
    """Keep lines in their original order while fitting the token budget."""
    chosen = []
    used = 0
    for index, line in sorted(lines):
        cost = count_tokens(line)
        if used + cost <= budget:
            chosen.append(line)
            used += cost
    return "\n".join(chosen)


def recent(text, budget, count_tokens):
    lines = text.splitlines()
    picked = []
    used = 0
    for index in range(len(lines) - 1, -1, -1):
        line = lines[index]
        cost = count_tokens(line)
        if used + cost <= budget:
            picked.append((index, line))
            used += cost
    return fit_lines(picked, budget, count_tokens)


def keyword(text, question, budget, count_tokens):
    lines = text.splitlines()
    query = set(words(question))
    tokenized = [words(line) for line in lines]
    df = Counter(w for row in tokenized for w in set(row))
    total = len(lines)
    scored = []
    for index, row in enumerate(tokenized):
        counts = Counter(row)
        score = 0.0
        for term in query:
            if counts[term]:
                idf = math.log((total + 1) / (df[term] + 1)) + 1.0
                score += counts[term] * idf
        scored.append((score, index))
    scored.sort(reverse=True)
    picked = []
    used = 0
    for score, index in scored:
        if score <= 0:
            break
        line = lines[index]
        cost = count_tokens(line)
        if used + cost <= budget:
            picked.append((index, line))
            used += cost
    return fit_lines(picked, budget, count_tokens)


def salient(text, budget, count_tokens):
    """Online heuristic: keep fact-like lines, then fill remaining budget with recent lines."""
    lines = text.splitlines()
    important = [(i, line) for i, line in enumerate(lines) if FACT_LIKE.search(line)]
    picked = []
    used = 0
    for index, line in important:
        cost = count_tokens(line)
        if used + cost <= budget:
            picked.append((index, line))
            used += cost
    seen = {i for i, _ in picked}
    for index in range(len(lines) - 1, -1, -1):
        if index in seen:
            continue
        line = lines[index]
        cost = count_tokens(line)
        if used + cost <= budget:
            picked.append((index, line))
            used += cost
    return fit_lines(picked, budget, count_tokens)


def oracle(text, facts, budget, count_tokens):
    lines = text.splitlines()
    keep = [line for line in lines if any(code in line for code in facts.values())]
    return fit_lines(list(enumerate(keep)), budget, count_tokens)


def select(text, question, policy, budget, count_tokens, facts=None):
    if policy == "recent":
        return recent(text, budget, count_tokens)
    if policy == "keyword":
        return keyword(text, question, budget, count_tokens)
    if policy == "salient":
        return salient(text, budget, count_tokens)
    if policy == "oracle":
        if facts is None:
            raise ValueError("Oracle selection requires facts")
        return oracle(text, facts, budget, count_tokens)
    if policy == "full":
        return text
    raise ValueError(f"Unknown policy: {policy}")
