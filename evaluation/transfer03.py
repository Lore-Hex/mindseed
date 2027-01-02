# SPDX-License-Identifier: Apache-2.0
"""Paired everyday reasoning tasks. The frozen evaluation seed is 851973062741."""

from itertools import combinations, pairwise, permutations
from random import Random

_NAMES = [
    "Asha",
    "Ben",
    "Cora",
    "Drew",
    "Eva",
    "Finn",
    "Gia",
    "Hugo",
    "Iris",
    "Joel",
    "Kai",
    "Lena",
    "Max",
    "Nina",
    "Omar",
    "Pia",
    "Quinn",
    "Rosa",
    "Sam",
    "Theo",
    "Uma",
    "Vera",
    "Will",
    "Xena",
    "Yara",
    "Zane",
]


def _list(words):
    return ", ".join(words[:-1]) + " and " + words[-1]


def _prompt(context, question):
    return f"{context} {question}\nAnswer:"


def _trades(r, k):
    place, thing = r.choice(
        [
            ("a book club party", "book"),
            ("a school fair", "prize"),
            ("a holiday gathering", "gift"),
            ("a neighborhood picnic", "basket"),
            ("a music club meeting", "record"),
            ("an art workshop", "sketch"),
            ("a birthday party", "parcel"),
            ("a craft night", "scarf"),
            ("a summer camp", "badge"),
            ("a garden club lunch", "plant"),
        ]
    )
    players = r.sample(_NAMES, 4)
    opening = r.choice(
        [
            f"At {place}, four friends sit down for a trading game.",
            f"Four people play a swap game together at {place}.",
            f"During {place}, a group of four tries a trading game.",
        ]
    )
    start = r.choice(
        [
            f"Each player starts with the {thing} they brought.",
            f"Everyone brings one {thing} and starts with it.",
            f"Each person brings a different {thing} to start with.",
        ]
    )
    rule = r.choice(
        [
            "In each trade the two players exchange whatever they currently hold.",
            "A swap means trading the items the two players hold at that moment.",
            "When two people trade, they exchange the items now in their hands.",
        ]
    )
    count = 3 + (k // 2) % 4
    forward = k % 2 == 0

    def answers(moves):
        held = {p: p for p in players}
        for x, y in moves:
            held[x], held[y] = held[y], held[x]
        return {owner: p for p, owner in held.items()} if forward else held

    def valid(moves):
        pairs = [set(pair) for pair in moves]
        return len(set.union(*pairs)) == 4 and all(a != b for a, b in pairwise(pairs))

    while True:
        left = [r.sample(players, 2) for _ in range(count)]
        pivot = r.randrange(1, count - 1)
        right = [pair[:] for pair in left]
        right[pivot][r.randrange(2)] = r.choice([p for p in players if p not in left[pivot]])
        if not (valid(left) and valid(right)):
            continue
        a, b = answers(left), answers(right)
        # Require a relevant trade on each side of the edited trade.
        before = answers(left[:pivot] if forward else left[pivot + 1 :])
        after = answers(left[: pivot + 1] if forward else left[pivot:])
        subjects = [p for p in players if a[p] != b[p] and before[p] != p and after[p] != a[p]]
        if subjects:
            who = r.choice(subjects)
            break

    if forward:
        question = r.choice(
            [
                f"Who ends up with the {thing} that {who} brought?",
                f"Which player finishes with the {thing} that {who} started with?",
                f"After the last trade, who holds the {thing} originally brought by {who}?",
            ]
        )
    else:
        question = r.choice(
            [
                f"Who brought the {thing} that {who} holds at the end?",
                f"Whose original {thing} does {who} finish with?",
                f"Who started with the {thing} that {who} ends up holding?",
            ]
        )
    links = ["First, "] + r.sample(["Then ", "Next, ", "After that, ", ""], count - 2)
    links.append(r.choice(["Finally, ", "Last, "]))
    lines = [
        link
        + r.choice(
            [
                "{} trades with {}.",
                "{} and {} swap.",
                "{} swaps with {}.",
                "{} and {} trade.",
            ]
        )
        for link in links
    ]

    def render(moves):
        story = " ".join(line.format(*pair) for line, pair in zip(lines, moves))
        return _prompt(f"{opening} {start} {rule} These are the only trades. {story}", question)

    return render(left), render(right), players, a[who], b[who]


_MINUTES = dict(
    enumerate(
        [
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
            "thirteen",
            "fourteen",
            "fifteen",
            "sixteen",
            "seventeen",
            "eighteen",
            "nineteen",
            "twenty",
        ],
        2,
    )
)
_MINUTES.update({25: "twenty-five", 30: "thirty", 35: "thirty-five", 40: "forty"})


def _clock(t):
    hour, minute = divmod(t, 60)
    return f"{hour % 12 or 12}:{minute:02d} {'AM' if hour < 12 else 'PM'}"


def _rides(r, k):
    name = r.choice(_NAMES)
    vehicle, stop = r.choice(
        [
            ("ferry", "island pier"),
            ("tram", "museum stop"),
            ("bus", "library stop"),
            ("shuttle", "hotel entrance"),
            ("train", "central station"),
            ("coach", "college gate"),
            ("water taxi", "market dock"),
            ("minibus", "park entrance"),
        ]
    )
    start = r.randint(6 * 60, 15 * 60)
    gap = r.choice([6, 8, 10, 12, 15, 20])
    timetable = r.choice(
        [
            f"The first {vehicle} leaves the {stop} at {_clock(start)}. Another leaves every {gap} minutes after that.",
            f"Starting at {_clock(start)}, a {vehicle} leaves the {stop} every {gap} minutes for the rest of the day.",
            f"Service from the {stop} begins with a {vehicle} at {_clock(start)}. Departures follow at intervals of {gap} minutes.",
        ]
    )
    early = k % 2 == 0
    fixed = r.randint(2, 9) if early else r.randint(3, 18)
    slack = r.choice([0, 1, r.randrange(gap)])
    short, long = r.choice(
        [(x, y) for x in _MINUTES for y in _MINUTES if slack < y - x <= slack + 2 * gap]
    )
    # Anchor the shorter journey close to a departure, including exact ties.
    sign = 1 if early else -1
    anchor = start + gap * r.randint(3, 7)
    time = _clock(anchor - sign * (short + fixed + slack))
    if early:
        movement = r.choice(
            [
                f"{name} sets out on foot at {time} and walks straight to the {stop} in {{}} minutes.",
                f"At {time}, {name} leaves home on foot. The walk to the {stop} takes {{}} minutes.",
                f"{name} leaves work at {time}. Walking directly to the {stop} takes {{}} minutes.",
            ]
        )
        rule = r.choice(
            [
                f"To board, passengers must arrive at the {stop} at least {fixed} minutes before departure.",
                f"Anyone at the {stop} at least {fixed} minutes before departure can board, but nobody arriving later can.",
                f"Boarding requires a minimum of {fixed} minutes at the {stop} before departure.",
            ]
        )
        question = r.choice(
            [
                f"What is the earliest departure time {name} can catch?",
                f"When does the first {vehicle} that {name} can board leave?",
                f"At what time does the earliest available {vehicle} for {name} depart?",
            ]
        )
    else:
        movement = r.choice(
            [
                f"The ride to the last stop takes {{}} minutes. From there the walk to work takes {fixed} minutes.",
                f"Each trip to the last stop lasts {{}} minutes, followed immediately by a walk of {fixed} minutes to work.",
                f"It takes {{}} minutes to reach the last stop and another {fixed} minutes on foot to get to work.",
            ]
        )
        rule = r.choice(
            [
                f"{name} can take any departure but must reach work by {time} at the latest.",
                f"{name} is free to board any {vehicle} and needs to arrive at work no later than {time}.",
                f"Any departure works for {name} as long as arrival at work is at or before {time}.",
            ]
        )
        question = r.choice(
            [
                f"What is the latest departure time {name} can choose?",
                f"When does the last {vehicle} that gets {name} to work on time depart?",
                f"What is the latest time {name} can leave the {stop} and still arrive on time?",
            ]
        )
    timetable += " All departures run on schedule."
    story = r.choice(
        [
            f"{timetable} {movement} {rule}",
            f"{timetable} {rule} {movement}",
            f"{rule} {timetable} {movement}",
        ]
    )

    def render(duration):
        return _prompt(story.format(_MINUTES[duration]), question)

    jumps = (long - short - slack + gap - 1) // gap
    other = anchor + sign * jumps * gap
    base = min(anchor, other) - r.randrange(4 - jumps) * gap
    options = [_clock(base + n * gap) for n in range(4)]
    return render(short), render(long), options, _clock(anchor), _clock(other)


_COLORS = [
    "red",
    "blue",
    "green",
    "gold",
    "black",
    "white",
    "pink",
    "gray",
    "yellow",
    "orange",
    "purple",
    "brown",
]
_OPPOSITE = {
    "left": "right",
    "right": "left",
    "is": "isn't",
    "isn't": "is",
    "two": "three",
    "three": "two",
}


def _facts(row):
    for x, y in combinations(range(4), 2):
        delta = row.index(y) - row.index(x)
        side = "left" if delta > 0 else "right"
        yield x, y, "order", side
        yield x, y, "touch", "is" if abs(delta) == 1 else "isn't"
        if abs(delta) == 1:
            yield x, y, "step", side
        else:
            yield x, y, "gap", "two" if abs(delta) == 2 else "three"


def _shelf_cases():
    possible = {}
    for row in permutations(range(4)):
        for fact in _facts(row):
            possible.setdefault(fact, set()).add(row)
    return possible


_ROWS = _shelf_cases()


def _shelves(r, k):
    thing, place = r.choice(
        [
            ("mug", "in a cafe"),
            ("vase", "at a pottery sale"),
            ("binder", "in a home office"),
            ("jar", "in a pantry"),
            ("pot", "in a garden shop"),
            ("bottle", "at a juice stand"),
            ("bowl", "in a kitchen"),
            ("tin", "in a bakery"),
            ("candle", "in a gift shop"),
            ("cup", "in a tea shop"),
        ]
    )
    colors = r.sample(_COLORS, 4)
    change = ("order", "step", "touch", "gap")[k % 4]
    while True:
        facts = list(_facts(r.sample(range(4), 4)))
        x, y, kind, word = r.choice([f for f in facts if f[2] == change])
        edit = (x, y, kind, word)
        alt = (x, y, kind, _OPPOSITE[word])
        common = r.sample([f for f in facts if f[:2] != (x, y)], r.choice([2, 3]))
        if len({f[:2] for f in common}) != len(common):
            continue
        if len({item for f in common + [edit] for item in f[:2]}) != 4:
            continue
        shared = set.intersection(*(_ROWS[f] for f in common))
        a, b = shared & _ROWS[edit], shared & _ROWS[alt]
        if len(a) != 1 or len(b) != 1:
            continue
        (row_a,) = a
        (row_b,) = b
        # No supporting clue can be dropped while retaining both unique layouts.
        for omit in common:
            rest = set.intersection(*(_ROWS[f] for f in common if f != omit))
            if len(rest & (_ROWS[edit] | _ROWS[alt])) == 2:
                break
        else:
            break

    opening = r.choice(
        [
            f"Four {thing}s stand in a single row on a shelf {place}. Each is a different color.",
            f"A shelf {place} has a row of four {thing}s, each a different color.",
            f"One shelf {place} holds four {thing}s of different colors in a straight line.",
        ]
    )
    rule = r.choice(
        [
            f"Facing the shelf, you see four consecutive spots with one {thing} in each.",
            f"From the front, the four positions run left to right with one {thing} per position.",
            f"Look straight at the shelf. The {thing}s fill four consecutive positions, one per spot.",
        ]
    )
    if any(f[2] == "gap" for f in common + [edit]):
        rule += " Adjacent spots are one position apart."
    templates = {
        "order": [
            "The {} is somewhere to the {} of the {}.",
            "The {} sits farther {} than the {}.",
        ],
        "step": [
            "The {} is immediately to the {} of the {}.",
            "The {} sits directly to the {} of the {}.",
        ],
        "touch": ["The {} {} next to the {}.", "The {} {} adjacent to the {}."],
        "gap": [
            "The {} is exactly {} positions away from the {}.",
            "The {} sits exactly {} places away from the {}.",
        ],
    }
    clues = common + [edit]
    r.shuffle(clues)
    lines = [r.choice(templates[f[2]]) for f in clues]
    pos = r.choice([p for p in range(4) if row_a[p] != row_b[p]])
    side = r.choice(["left", "right"])
    ordinal = ["first", "second", "third", "fourth"][pos if side == "left" else 3 - pos]
    question = r.choice(
        [
            f"What color is the {ordinal} {thing} from the {side}?",
            f"Counting from the {side}, what color is the {ordinal} {thing}?",
            f"Which color occupies the {ordinal} position from the {side}?",
        ]
    )

    def render(changed):
        sentences = []
        for clue, line in zip(clues, lines):
            u, v, _, token = alt if changed and clue == edit else clue
            sentences.append(line.format(f"{colors[u]} {thing}", token, f"{colors[v]} {thing}"))
        return _prompt(" ".join([opening, rule] + sentences), question)

    return render(False), render(True), colors, colors[row_a[pos]], colors[row_b[pos]]


_PRODUCTS = [
    ("lunch box", "bread soup rice cheese grapes salad beans"),
    ("snack bag", "crackers raisins almonds pretzels popcorn peanuts dates"),
    ("salad", "lettuce spinach onions olives carrots peppers tomatoes"),
    ("breakfast box", "toast eggs yogurt cereal berries granola waffles"),
    ("craft kit", "glue felt beads ribbon paper paint string"),
    ("school pack", "pens pencils markers erasers folders notebooks rulers"),
    ("sewing kit", "needles thread buttons pins scissors snaps zippers"),
    ("travel pouch", "soap tissues wipes bandages sunscreen shampoo toothpaste"),
    ("spice blend", "cumin cinnamon pepper salt paprika ginger turmeric"),
    ("stew mix", "potatoes lentils peas beans onions celery carrots"),
]
_BRANDS = [
    "Birch",
    "Cedar",
    "Spruce",
    "Willow",
    "Oak",
    "Maple",
    "Elm",
    "Pine",
    "Aspen",
    "Cypress",
    "Poplar",
    "Hazel",
]


def _kits(r, k):
    name = r.choice(_NAMES)
    product, inventory = r.choice(_PRODUCTS)
    goods = inventory.split()
    brands = r.sample(_BRANDS, 4)
    mode = k % 5
    ranking = (k // 5) % 4
    priced = ranking < 2
    size = "most" if ranking == 2 else "fewest"
    fixed, first, second = r.sample(goods, 3)
    replace_first = r.choice([True, False])

    def needs(token):
        return (token, fixed) if replace_first else (fixed, token)

    def choose(token):
        x, y = needs(token)
        candidates = []
        for label, contents, cost in zip(brands, lists, prices):
            p, q = x in contents, y in contents
            if (p and q, p and not q, p or q, p != q, not p and not q)[mode]:
                score = cost if priced else len(contents)
                if not priced and size == "most":
                    score = -score
                candidates.append((score, label))
        return sorted(candidates)

    while True:
        prices = r.sample(range(4, 16), 4)
        counts = [r.randint(2, 5) for _ in brands] if priced else r.sample(range(2, 6), 4)
        lists = [r.sample(goods, count) for count in counts]
        if not all(0 < sum(t in group for group in lists) < 4 for t in (fixed, first, second)):
            continue
        a, b = choose(first), choose(second)
        if a and b and len(a) + len(b) >= 3 and a[0][1] != b[0][1]:
            break

    opening = r.choice(
        [
            f"{name} is picking out a single {product}. Each description lists everything included.",
            f"{name} will buy just one {product}. The four brands list their full contents.",
            f"{name} needs one {product}. Nothing is included beyond what each brand lists.",
        ]
    )
    if not priced:
        opening += " Count each listed entry as one item."
    descriptions = []
    for label, contents, cost in zip(brands, lists, prices):
        verb = r.choice(["contains", "includes", "comes with"])
        price = f" costs ${cost} and" if priced else ""
        descriptions.append(f"{label}{price} {verb} {_list(contents)}.")
    condition = r.choice(
        [
            ["must contain both {} and {}", "needs to include {} as well as {}"],
            ["must include {} but not {}", "has to contain {} and leave out {}"],
            ["must include at least one of {} and {}", "must contain {} or {} or both"],
            ["must include exactly one of {} and {}", "must contain either {} or {} but not both"],
            ["must contain neither {} nor {}", "has to exclude both {} and {}"],
        ][mode]
    )
    constraint = f"The {product} {condition}."
    if priced:
        preference = r.choice(
            [
                f"Among the brands that qualify, {name} chooses the one with the lowest price.",
                f"{name} buys the cheapest brand that meets this requirement.",
            ]
        )
    else:
        preference = r.choice(
            [
                f"Among qualifying brands, {name} wants the one with the {size} different items.",
                f"Of the brands meeting this requirement, {name} picks the one with the {size} distinct items.",
            ]
        )
    question = r.choice(
        [
            f"Which brand does {name} buy?",
            f"What brand does {name} choose?",
            f"Which brand of {product} will {name} take?",
        ]
    )
    rules = [constraint, preference]
    body = descriptions + rules if r.choice([True, False]) else rules + descriptions

    def render(token):
        return _prompt(" ".join([opening] + body).format(*needs(token)), question)

    return render(first), render(second), brands, a[0][1], b[0][1]


def items(seed: int):
    """Return fresh records in evaluation order, with zero-based answer keys."""
    r = Random(seed)
    families = [
        ("trades", _trades),
        ("rides", _rides),
        ("shelves", _shelves),
        ("kits", _kits),
    ]
    offsets = [1, 2, 3, r.randint(1, 3)]
    r.shuffle(offsets)
    records = []
    seen = set()
    for (family, build), offset in zip(families, offsets):
        # Eight copies of each directed change plus a balanced extra four.
        slots = list(permutations(range(4), 2)) * 8
        slots.extend((p, (p + offset) % 4) for p in range(4))
        r.shuffle(slots)
        for k, (i, j) in enumerate(slots):
            while True:
                a, b, options, first, second = build(r, k)
                if a not in seen and b not in seen:
                    break
            seen.update((a, b))
            if r.randrange(2):
                a, b, first, second = b, a, second, first
            others = [x for x in options if x != first and x != second]
            r.shuffle(others)
            choices = [first if p == i else second if p == j else others.pop() for p in range(4)]
            records.append({"family": family, "a": a, "b": b, "options": choices, "i": i, "j": j})
    r.shuffle(records)
    return records
