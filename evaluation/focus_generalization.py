# SPDX-License-Identifier: Apache-2.0
"""Paired, self-contained reasoning items. The two prompts share one answer list."""

from itertools import pairwise, permutations
from random import Random

_NAMES = [
    "Ada",
    "Ben",
    "Cal",
    "Dee",
    "Eli",
    "Fay",
    "Gus",
    "Ivy",
    "Jay",
    "Kim",
    "Lee",
    "Max",
    "Nia",
    "Pat",
    "Ray",
    "Sam",
    "Tess",
    "Uma",
    "Wes",
    "Zoe",
]


def _routing(r):
    site = r.choice(
        [
            "clinic",
            "book fair",
            "job fair",
            "museum",
            "test center",
            "film festival",
            "town hall",
            "trade show",
        ]
    )
    codes = r.sample(range(10, 100), 4)
    colors = r.sample(["red", "blue", "green", "gold", "pink", "gray", "black", "white"], 4)
    leads = r.sample(_NAMES, 4)
    key = [f"{n} means {c}" for n, c in zip(codes, colors)]
    staff = [f"{p} runs the {c} desk." for p, c in zip(leads, colors)]
    intro = f"At the {site}, a ticket code tells you which color desk to visit."
    facts = [
        "Code key: " + ", ".join(r.sample(key, 4)) + ".",
        " ".join(r.sample(staff, 4)),
        f"Our group of {r.randint(2, 9)} has ticket code {{}}.",
    ]
    return intro, facts, "Who runs our assigned desk?", list(zip(codes, leads)), leads


def _amenities(r):
    kind, x, y = r.choice(
        [
            ("cabin", "a porch", "a stove"),
            ("bike", "lights", "a basket"),
            ("van", "a ramp", "a roof rack"),
            ("boat", "a motor", "a canopy"),
            ("room", "a projector", "a whiteboard"),
            ("tent", "a mat", "a lamp"),
            ("studio", "mirrors", "a piano"),
            ("flat", "a balcony", "a bath"),
        ]
    )
    labels = r.sample(
        ["Oak", "Elm", "Ash", "Pine", "Moon", "Star", "Lake", "Bay", "Hill", "Sky", "Reed", "Rose"],
        4,
    )
    # The low bit stands for x, the high bit for y.
    facts = [f"All four are available at {r.randint(1, 8)} pm."]
    for bit, feature in [(1, x), (2, y)]:
        yes = [s for k, s in enumerate(labels) if k & bit]
        a, b = r.sample(yes, 2)
        facts.append(f"Only {a} and {b} have {feature}.")
    w, u, v, z = r.sample(labels, 4)
    intro = f"The four rental {kind}s are named {w}, {u}, {v} and {z}."
    change = r.choice([1, 2])
    fixed = r.choice([0, 3 ^ change])

    def word(bit):
        return "{}" if bit == change else ("with" if bit == fixed else "without")

    facts.append(f"We need one {word(1)} {x} and {word(2)} {y}.")
    cases = [("without", labels[fixed]), ("with", labels[fixed | change])]
    return intro, facts, f"Which {kind} fits?", cases, labels


def _schedule(r):
    event = r.choice(
        [
            "a recital",
            "an audition",
            "a photo shoot",
            "a workshop",
            "a tryout",
            "a talent show",
            "a reading",
            "a dress rehearsal",
        ]
    )
    intro = f"At {event}, four people take one turn each, one at a time."
    people = r.sample(_NAMES, 4)
    cut = r.randint(1, 3)
    left, right = people[:cut], people[cut:]
    facts = [
        f"Each turn lasts {r.randint(2, 9)} minutes.",
        f"{r.choice(left)} goes {{}} than {r.choice(right)}.",
    ]
    # Adjacency fixes each block internally. Only the order of the blocks changes.
    for block in (left, right):
        for a, b in pairwise(block):
            facts.append(
                r.choice([f"{a} goes immediately before {b}.", f"{b} goes immediately after {a}."])
            )
    k = r.randrange(4)
    slot = ["first", "second", "third", "fourth"][k]
    cases = [("earlier", people[k]), ("later", (right + left)[k])]
    return intro, facts, f"Who goes {slot}?", cases, people


def _packing(r):
    site, unit, pack = r.choice(
        [
            ("bakery", "rolls", "bag"),
            ("florist", "roses", "bundle"),
            ("print shop", "cards", "pack"),
            ("farm", "eggs", "carton"),
            ("craft shop", "beads", "kit"),
            ("nursery", "plants", "tray"),
            ("market", "apples", "basket"),
            ("deli", "cookies", "tin"),
        ]
    )
    size = r.randint(2, 6)
    low = r.randint(2, 7)
    counts = range(low, low + 4)
    options = list(map(str, counts))
    usable = [n * size + r.randrange(size) for n in counts]
    if r.randrange(2):
        total, held = "{}", r.randint(3 * size, 5 * size)
        values = [n + held for n in usable]
    else:
        total, held = (low + 4) * size + r.randint(1, size), "{}"
        values = [total - n for n in usable]
    intro = f"A {site} has {total} {unit}."
    facts = [
        f"The {site} sets aside {held} {unit} for a customer.",
        f"Each full {pack} holds {size} {unit}.",
        f"The price per {pack} is ${r.randint(3, 12)}.",
    ]
    ask = f"What is the maximum number of full {pack}s possible with the remaining {unit}?"
    return intro, facts, ask, list(zip(values, options)), options


def items(seed):
    """Yield 100 pairs per family; i and j index the answers to a and b."""
    r = Random(seed)
    rows, seen = [], set()
    # Each family adds a balanced set of four transitions to eight of each.
    # Using all three rotations covers every directed transition once more.
    slots = r.sample(range(4), 4)
    shifts = [1, 2, 3, r.randint(1, 3)]
    r.shuffle(shifts)
    families = (_routing, _amenities, _schedule, _packing)
    for build, shift in zip(families, shifts, strict=True):
        pairs = list(permutations(slots, 2)) * 8
        pairs.extend(zip(slots, slots[shift:] + slots[:shift]))
        r.shuffle(pairs)
        for i, j in pairs:
            while True:
                intro, facts, ask, cases, choices = build(r)
                r.shuffle(facts)
                prompt = " ".join([intro, *facts, ask]) + "\nAnswer:"
                (x, first), (y, second) = r.sample(cases, 2)
                a, b = prompt.format(x), prompt.format(y)
                if a not in seen and b not in seen:
                    break
            seen.update((a, b))
            rest = [s for s in choices if s not in (first, second)]
            r.shuffle(rest)
            options = [first if k == i else second if k == j else rest.pop() for k in range(4)]
            rows.append(
                {"family": build.__name__[1:], "a": a, "b": b, "options": options, "i": i, "j": j}
            )
    r.shuffle(rows)
    yield from rows
