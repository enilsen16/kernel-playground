"""Synthetic long logs with early planted facts for the slot-memory experiment."""
import random

ADJECTIVES = (
    "Amber", "Brisk", "Calm", "Copper", "Crystal", "Dusty", "Ember", "Frost",
    "Golden", "Hollow", "Iron", "Jade", "Kestrel", "Lunar", "Misty", "Noble",
    "Opal", "Pale", "Quiet", "Red", "Silver", "Stone", "Thorn", "Umber",
    "Vivid", "Warm", "White", "Yellow",
)
NOUNS = (
    "Beacon", "Canyon", "Delta", "Finch", "Grove", "Harbor", "Island", "Juniper",
    "Kite", "Ledge", "Meadow", "Nest", "Otter", "Pine", "Quarry", "Ridge",
    "Spire", "Thicket", "Valley", "Wharf", "Yard", "Zephyr",
)
FILLER = (
    "At {hh:02d}:{mm:02d}, sensor {n} recorded {v} units in zone {z}.",
    "A routine check logged {v} samples from pump {n} during shift {z}.",
    "Maintenance noted {v} cycles on line {n} at station {z}.",
    "Weather at zone {z} was clear with wind {v} knots at {hh:02d}:{mm:02d}.",
    "The operator inspected {v} valves near marker {n} in zone {z}.",
)
SYSTEM = ("Use the memory slots to answer the question. Reply with only the "
          "5-digit access code, or unknown if it is not in the slots.")


def names():
    for a in ADJECTIVES:
        for n in NOUNS:
            yield f"{a} {n}"


def count_with(tokenizer):
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False))


def filler_line(rng):
    return rng.choice(FILLER).format(
        hh=rng.randrange(24), mm=rng.randrange(60), n=rng.randrange(1, 999),
        v=rng.randrange(1, 999), z=chr(rng.randrange(65, 91)) + str(rng.randrange(1, 10)))


def make_log(seed, length_tokens, count_tokens, fact_count=4):
    rng = random.Random(seed)
    chosen = rng.sample(list(names()), fact_count)
    codes = [str(x) for x in rng.sample(range(10000, 100000), fact_count)]
    facts = dict(zip(chosen, codes))
    fact_lines = [f"The access code for {name} is {code}." for name, code in facts.items()]
    filler = []
    total = 0
    while total < length_tokens:
        line = filler_line(rng)
        filler.append(line)
        total += count_tokens(line)
    slots = rng.sample(range(max(1, int(len(filler) * 0.9))), fact_count)
    for position, line in sorted(zip(slots, fact_lines), reverse=True):
        filler.insert(position, line)
    text = "\n".join(filler)
    questions = []
    for name, code in facts.items():
        questions.append(dict(kind="exact", question=f"What is the access code for {name}?",
                              name=name, gold=code))
        questions.append(dict(kind="paraphrase",
                              question=f"Which access code belongs to {name}?",
                              name=name, gold=code))
    return dict(seed=seed, length=length_tokens, text=text, facts=facts, questions=questions)


def prompt(slots, question):
    return f"Memory slots:\n{slots}\n\nQuestion: {question}"


def chat_row(slots, question, answer):
    return dict(messages=[
        dict(role="system", content=SYSTEM),
        dict(role="user", content=prompt(slots, question)),
        dict(role="assistant", content=answer),
    ])
