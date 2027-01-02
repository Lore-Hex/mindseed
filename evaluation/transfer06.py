# SPDX-License-Identifier: Apache-2.0
"""Paired English reasoning items and matched answer-preserving controls."""

import random
import re

SEED = 72460231353

_NAMES = [
    "Amy",
    "Ben",
    "Cara",
    "Dan",
    "Ella",
    "Finn",
    "Grace",
    "Hugo",
    "Ivy",
    "Jack",
    "Kate",
    "Leo",
    "Mia",
    "Noah",
    "Olive",
    "Pete",
    "Rose",
    "Sam",
    "Tess",
    "Will",
    "Zoe",
    "Max",
    "Lily",
    "Paul",
    "Ruth",
]
_ALIASES = [
    "Anna",
    "Bob",
    "Chloe",
    "Dave",
    "Emma",
    "Frank",
    "Gina",
    "Hank",
    "Iris",
    "James",
    "Kim",
    "Luke",
    "Mary",
    "Nick",
    "Opal",
    "Phil",
    "Ruby",
    "Sean",
    "Tina",
    "Wade",
    "Jane",
    "Mark",
    "Lisa",
    "Pat",
    "Rita",
]
_RENAME = dict(zip(_NAMES, _ALIASES, strict=True))
_NAME = re.compile(r"\b(?:" + "|".join(_NAMES) + r")\b")
_ROOMS = ("red", "blue", "green", "yellow")


def _shop(rng, name, words, order, reverse, targets):
    # Leave room for a budget strictly between consecutive prices.
    prices = [rng.randint(1, 3)]
    for _ in range(3):
        prices.append(prices[-1] + rng.randint(2, 4))
    facts = []
    for k in order:
        price = prices[k]
        unit = "coin" if price == 1 else "coins"
        facts.append(f"A {words[k]} costs {price} {unit}.")
    intro = " ".join(facts)
    end = f"They buy the most expensive item they can afford. What does {name} buy?"

    def render(k):
        limit = prices[k + 1] - 1 if k < 3 else prices[k] + 2
        budget = rng.randint(prices[k] + 1, limit)
        return f"{intro} {name} has {budget} coins. {end}"

    return render(targets[0]), render(targets[1])


def _boxes(rng, name, words, order, reverse, targets):
    intro = " ".join(f"Box {k + 1} holds a {words[k]}." for k in order)
    x, y = [k + 1 for k in targets]
    first, second = (y, x) if reverse else (x, y)
    end = (
        f"The other two stay open. A hose sprays boxes {first} and {second}. "
        "Only the contents of open boxes hit by the spray get wet. Which item gets wet?"
    )
    fixed = rng.choice([k for k in range(1, 5) if k not in (x, y)])
    fixed_first = rng.choice((False, True))

    def render(closed):
        lids = f"{fixed} and {closed}" if fixed_first else f"{closed} and {fixed}"
        return f"{intro} {name} shuts the lids on boxes {lids}. {end}"

    return render(y), render(x)


def _table(rng, name, words, order, reverse, targets):
    people = [name, *rng.sample(("Alex", "Colin", "Beth", "Jo", "Drew", "May"), 3)]
    rng.shuffle(people)
    seats = ", ".join(people[:3]) + " and " + people[3]
    facts = " ".join(f"{people[k]} has a {words[k]}." for k in order)
    recipient = (targets[0] + (-1 if reverse else 1)) % 4
    intro = f"Clockwise around a table sit {seats}. {facts}"
    end = f"Which fruit does {people[recipient]} receive?"

    def render(direction):
        return f"{intro} Everyone passes their fruit one seat {direction}. {end}"

    cw, ccw = render("clockwise"), render("counterclockwise")
    return (ccw, cw) if reverse else (cw, ccw)


def _camp(rng, name, words, order, reverse, targets):
    facts = [f"{words[k]} in the {_ROOMS[k]} room" for k in order]
    intro = "At camp, children " + ", ".join(facts[:3]) + " and " + facts[3] + "."
    wet, dry = targets[::-1] if reverse else targets
    rules = [f"to the {_ROOMS[wet]} room if it rains", f"to the {_ROOMS[dry]} room if it stays dry"]
    rng.shuffle(rules)
    rule = f"{name} goes {rules[0]} and {rules[1]}."
    end = f"What will {name} do at camp?"

    def render(weather):
        return f"{intro} {rule} Today it {weather}. {end}"

    rain, dry_day = render("rains"), render("stays dry")
    return (dry_day, rain) if reverse else (rain, dry_day)


_FAMILIES = (
    ("shop", ("hat", "pen", "book", "cup"), _shop),
    ("boxes", ("sock", "cap", "scarf", "glove"), _boxes),
    ("table", ("pear", "plum", "peach", "banana"), _table),
    ("camp", ("sing", "read", "paint", "dance"), _camp),
)


def _gaps(rng):
    # XOR by each nonzero gap pairs every position with a different partner.
    gaps = [1, 2, 3] * 8 + [rng.randint(1, 3)]
    rng.shuffle(gaps)
    return gaps


def _layout(rng, gap):
    first = rng.randrange(4)
    second = first ^ gap
    rest = [k for k in range(4) if k not in (first, second)]
    rng.shuffle(rest)
    return [first, second, *rest]


def items(seed: int) -> list[dict]:
    rng = random.Random(seed)
    result = []
    for family, vocabulary, render in _FAMILIES:
        names = rng.sample(_NAMES, len(_NAMES))
        blocks = zip(names, _gaps(rng), _gaps(rng), _gaps(rng), _gaps(rng), strict=True)
        for name, role_gap, mention_gap, word_gap, index_gap in blocks:
            # The two possible senders at the table sit opposite each other.
            roles = _layout(rng, 2 if family == "table" else role_gap)
            mentions = _layout(rng, mention_gap)
            labels = _layout(rng, word_gap)
            indices = _layout(rng, index_gap)
            flips = rng.sample([False, False, True, True], 4)
            for row, shift in enumerate((0, 2, 3, 1)):
                # row, shift and row ^ shift each visit all four values.
                # This crosses word, mention and option slots in each block.
                order = [0] * 4
                words = [""] * 4
                options = [""] * 4
                positions = [roles[t ^ row] for t in range(4)]
                for t, role in enumerate(positions):
                    order[mentions[t ^ shift]] = role
                    words[role] = vocabulary[labels[t ^ row ^ shift]]
                    options[indices[t ^ row]] = words[role]
                a, b = render(rng, name, words, order, flips[row], positions[:2])
                result.append(
                    {
                        "family": family,
                        "options": options,
                        "a": a + "\nAnswer:",
                        "b": b + "\nAnswer:",
                        "i": indices[row],
                        "j": indices[1 ^ row],
                    }
                )
    rng.shuffle(result)
    return result


def invariants(seed: int) -> list[dict]:
    controls = []
    for pair in items(seed):
        renamed = _NAME.sub(lambda m: _RENAME[m[0]], pair["a"])
        controls.append({**pair, "b": renamed, "j": pair["i"]})
    return controls
