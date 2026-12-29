# SPDX-License-Identifier: Apache-2.0
"""Print original, fictional training examples as JSONL. Not part of the published mixes."""

import argparse
import itertools
import json
import random


def quartet(rng, family):
    """Cross two queries with two worlds, holding the set of input values fixed."""
    a, b, decoy = rng.sample(("Cedar", "Aspen", "Pine", "Oak", "Alder", "Elm"), 3)
    left, right, unused = rng.sample(("red", "blue", "white", "gray", "yellow", "purple"), 3)
    one, two, other = rng.sample(range(10, 100), 3)
    x, y, z, old_a, old_b = map(str, rng.sample(range(100, 1000), 5))
    if family == "revision":
        intro = f"An old list priced {a} at {old_a} cents and {b} at {old_b} cents."
        updates = [f"The new price of {name} is {{}} cents." for name in (a, b, decoy)]
        questions = [f"How many cents does {name} cost now?" for name in (a, b)]
    elif family == "route":
        intro = f"The {a} train takes track {one}. The {b} train takes track {two}."
        updates = [f"Track {n} leads to gate {{}}." for n in (one, two, other)]
        questions = [f"Which gate will the {name} train reach?" for name in (a, b)]
    elif family == "reverse":
        intro = "Each badge opens just one locker."
        updates = [f"Badge {{}} opens locker {n}." for n in (one, two, other)]
        questions = [f"Which badge opens locker {n}?" for n in (one, two)]
    elif family == "trace":
        intro = f"Start with {one} in the {left} column and {two} in the {right} column."
        updates = [f"Add {{}} to the {label} column." for label in (left, right, unused)]
        questions = [f"What is the final number in the {label} column?" for label in (left, right)]
        intro += f" Start the {unused} column at {other}."
    else:
        raise ValueError("unknown family")

    order = rng.sample(range(3), 3)
    for world, numbers in enumerate(((x, y, z), (y, x, z))):
        text = intro + " " + " ".join(updates[i].format(numbers[i]) for i in order)
        for query, question in enumerate(questions):
            answer = numbers[query]
            if family == "trace":
                answer = str((one, two)[query] + int(answer))
            yield {
                "world": world,
                "query": query,
                "prompt": f"[Practice] {text}\nQuestion: {question}\nAnswer:",
                "answer": answer,
            }


def pilot(groups):
    rng = random.Random(39311)
    families = itertools.cycle(("revision", "route", "reverse", "trace"))
    for group in range(groups):
        family = next(families)
        items = list(quartet(rng, family))
        rng.shuffle(items)
        for item in items:
            yield {"family": family, "group": group, **item}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.groups <= 1024:
        parser.error("pilot only: choose between 1 and 1024 groups")
    for row in pilot(args.groups):
        print(json.dumps(row))
