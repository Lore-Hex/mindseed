# SPDX-License-Identifier: Apache-2.0
"""Paired everyday reasoning questions for the fifth blind transfer exam."""

from itertools import product
from random import Random

SEED = 71245017899

_NAMES = [
    "Ada",
    "Ben",
    "Cara",
    "Dale",
    "Emma",
    "Finn",
    "Gus",
    "Hana",
    "Iris",
    "Jack",
    "Kim",
    "Leo",
    "Maya",
    "Noah",
    "Omar",
    "Pia",
    "Rosa",
    "Sam",
    "Tess",
    "Will",
    "Zoe",
    "Luis",
    "Ruby",
    "Nora",
    "Mina",
    "Theo",
    "Alex",
    "Jay",
    "Eve",
    "Max",
]

_SWAPS = (
    ("Four friends trade fruit at the lunch table.", "apple pear peach plum"),
    ("Four children try different instruments in music class.", "drum bell flute horn"),
    ("Four neighbors swap tools at a garden club meeting.", "rake hoe shovel trowel"),
    ("Four actors each need a prop for a play.", "cane basket fan cup"),
    ("Four cousins pick toys from a box in the playroom.", "doll truck robot ball"),
    ("Four friends try on accessories in a costume shop.", "hat scarf belt mask"),
    ("Four children trade snacks during a break at camp.", "cookie muffin banana roll"),
    (
        "Four cooks practice using different tools in a cooking class.",
        "whisk fork spoon ladle",
    ),
    ("Four students share supplies at the art table.", "brush pen pencil crayon"),
    ("Four neighbors bring plants to a local plant swap.", "fern rose lily cactus"),
)

_DEALS = (
    "{0} has the {4} and {1} has the {5}. {2} has the {6} and {3} has the {7}.",
    "{0} holds the {4}, while {1} holds the {5}. {2} holds the {6}, while {3} holds the {7}.",
    "{0} starts with the {4}. {1} starts with the {5}. {2} takes the {6} and {3} takes the {7}.",
    "At first, {0} carries the {4} and {1} carries the {5}. {2} has the {6}, and {3} has the {7}.",
    "First {0} picks up the {4} and {1} picks up the {5}. Then {2} takes the {6} and {3} takes the {7}.",
)

_TRADES = (
    "Then {} and {} trade with each other, and {} and {} do the same.",
    "Next, {} trades with {}. At the same time, {} trades with {}.",
    "Next, {} and {} swap what they have. So do {} and {}.",
    "In a single round of trades, {} swaps with {} while {} swaps with {}.",
    "Once everyone is ready, {} exchanges items with {} and {} exchanges items with {}.",
)

_SHOW = (
    "Afterward, {} shows the group what they got. Which item do they show?",
    "After the trades, {} holds up their new item. What do they hold up?",
    "Now {} puts what they received on the table. What goes on the table?",
    "After the swaps, {} hands their new item to a friend. What does the friend get?",
    "Finally, {} describes what they got in the trade. Which item are they describing?",
)

_HOLDER = (
    "Afterward, the person with the {} steps forward. Who steps forward?",
    "After the trades, the person holding the {} goes first. Who goes first?",
    "Now the person with the {} sits down. Who sits down?",
    "After both swaps, the person with the {} raises a hand. Who raises a hand?",
    "Finally, it is time to find the {}. Who has it now?",
)


def _casts(rng, size):
    """Keep the two uses of each story template distinct for every seed."""
    names = rng.sample(_NAMES, 2 * size)
    return names[:size], names[size:]


def _exchange(rng):
    for scene, objects in _SWAPS:
        for k, deal in enumerate(_DEALS):
            for ask_holder, people in enumerate(_casts(rng, 4)):
                things = rng.sample(objects.split(), 4)
                order = rng.sample(range(4), 4)
                trade = _TRADES[k].format(*(people[i] for i in order))
                start = f"{scene} {deal.format(*people, *things)} {trade} "
                if ask_holder:
                    cue, answers, end = things, people, _HOLDER[k]
                else:
                    cue, answers, end = people, things, _SHOW[k]

                # In trading order each adjacent pair exchanges possessions.
                p, q, r, s = order
                partner = {p: q, q: p, r: s, s: r}
                x, y = rng.sample(range(4), 2)
                yield (
                    start + end.format(cue[x]),
                    start + end.format(cue[y]),
                    answers,
                    answers[partner[x]],
                    answers[partner[y]],
                )


_CHOICES = (
    (
        "Each friend at the cafe chose one drink and one snack.",
        "tea",
        "coffee",
        "toast",
        "fruit",
    ),
    (
        "Each hiker picked a lunch and a dessert for the trip.",
        "a wrap",
        "a sandwich",
        "a cookie",
        "a brownie",
    ),
    (
        "At the craft fair, each child chose one material and one tool.",
        "paper",
        "felt",
        "a brush",
        "a ruler",
    ),
    (
        "Each guest at the party picked one game and one prize.",
        "chess",
        "darts",
        "a kite",
        "a puzzle",
    ),
    (
        "Each traveler chose how to get to camp and where to sleep.",
        "the bus",
        "the train",
        "a cabin",
        "a tent",
    ),
    (
        "Each student picked a topic and a way to present it.",
        "space",
        "weather",
        "a poster",
        "a talk",
    ),
    (
        "For the race, each runner chose a shirt color and a start time.",
        "red",
        "blue",
        "noon",
        "sunrise",
    ),
    (
        "Each shopper chose one herb and one kind of pot.",
        "mint",
        "basil",
        "a clay pot",
        "a metal pot",
    ),
    (
        "Each neighbor picked one task and one day for the park cleanup.",
        "raking",
        "planting",
        "Saturday",
        "Sunday",
    ),
    (
        "At camp, each child picked a morning sport and an afternoon activity.",
        "tennis",
        "soccer",
        "painting",
        "singing",
    ),
)

_GROUPS = (
    "{} and {} both chose {}, while {} and {} decided on {}.",
    "{} and {} went for {}. {} and {} picked {}.",
    "{} and {} went with {}, but {} and {} settled on {}.",
    "{} and {} selected {}; {} and {} selected {}.",
    "{} and {} picked {}. In contrast, {} and {} selected {}.",
)

_MATCH = (
    "Just one person in the group chose both {} and {}. Who made that choice?",
    "One slip shows two choices: {} and {}. Whose choices are on that slip?",
    "I remember choosing {} and {}. Which of the four people am I?",
    "One person recorded their own choices as {} and {}. Who wrote down those choices?",
    "The last person to decide picked {} and {}. Who made their decision last?",
)


def _group_fact(rng, template, left, right, choices):
    a, b = rng.sample(left, 2)
    c, d = rng.sample(right, 2)
    return template.format(a, b, choices[0], c, d, choices[1])


def _matching(rng):
    for scene, u, v, w, z in _CHOICES:
        for k, end in enumerate(_MATCH):
            for axis, people in enumerate(_casts(rng, 4)):
                rows = rng.sample((u, v), 2)
                cols = rng.sample((w, z), 2)
                p, q, r, s = people
                first = _group_fact(rng, _GROUPS[k], (p, q), (r, s), rows)
                next_group = _GROUPS[(k + 1) % len(_GROUPS)]
                second = _group_fact(rng, next_group, (p, r), (q, s), cols)
                start = f"{scene} {first} {second} "
                # Each person occupies one cell in a two-by-two table.
                cues = list(product(rows, cols))
                i = rng.randrange(4)
                j = i ^ (2 if axis == 0 else 1)
                yield (
                    start + end.format(*cues[i]),
                    start + end.format(*cues[j]),
                    people,
                    people[i],
                    people[j],
                )


_NUMBERS = [
    "zero",
    "one",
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
]

_STOCK = (
    ("At a bake sale, two helpers look after the snack table.", "basket", "muffins"),
    (
        "Two teachers share supplies in a classroom at the local school.",
        "drawer",
        "pencils",
    ),
    ("At a farm stand, two cousins are sorting fruit for sale.", "crate", "apples"),
    ("Two coaches share equipment for practice at the sports field.", "bag", "balls"),
    (
        "At a swimming pool, two workers are checking the clean laundry.",
        "cupboard",
        "towels",
    ),
    ("Two friends are sorting donations for a library book sale.", "box", "books"),
    ("Two campers are getting the kitchen ready for a group meal.", "cabinet", "cups"),
    (
        "Two children are looking through a collection from a beach trip.",
        "jar",
        "shells",
    ),
    (
        "Two helpers are getting supplies ready for an evening craft class.",
        "tin",
        "buttons",
    ),
    (
        "Two neighbors are organizing the tools in their shared workshop.",
        "case",
        "drill bits",
    ),
)

_COUNTS = (
    (
        (1, -1),
        (
            "At first there are {start} {things} in the {place}. {p} puts {x} more in. "
            "Later, {q} takes {y} out. Nothing else goes into or out of the {place}. "
            "How many {things} are in the {place} now?"
        ),
    ),
    (
        (-1, 1),
        (
            "{p} counts {start} {things} in the {place} before anyone starts work. "
            "{q} removes {x} of them. Later that day, {p} adds {y} new ones. "
            "Those are the only changes. How many {things} are in the {place} at the end?"
        ),
    ),
    (
        (-1, -1),
        (
            "The {place} starts out with {start} {things} in it. First {p} takes out {x} "
            "of them and sets them aside. Then {q} takes out {y} more and sets those aside too. "
            "Neither puts any back. How many {things} are left in the {place}?"
        ),
    ),
    (
        (1, 1),
        (
            "There are already {start} {things} in the {place} when they arrive. "
            "{p} adds {x} more to the {place}, and {q} puts in another {y}. "
            "Nobody takes anything out. How many {things} does the {place} hold now?"
        ),
    ),
    (
        (-1, -1),
        (
            "The plan is to have {start} {things} in the {place} by noon. It is empty "
            "when they begin. {p} puts in {x} {things} and {q} contributes another {y}. "
            "How many more {things} do they still need to reach their goal?"
        ),
    ),
)


def _supplies(rng):
    for scene, place, things in _STOCK:
        for k, ((first, second), story) in enumerate(_COUNTS):
            for turn, (p, q) in enumerate(_casts(rng, 2)):
                # Leave room for both changes, even when both go the same way.
                starts = {-2: range(12, 16), 0: range(8, 12), 2: range(4, 8)}[
                    first + second
                ]
                amounts = range(2, 6)
                a = [rng.choice(starts), *rng.sample(amounts, 2)]
                b = a.copy()
                changed = (k + turn) % 3
                pool = starts if changed == 0 else amounts
                b[changed] = rng.choice([n for n in pool if n not in a])

                prompts, totals, near = [], [], set()
                for start, x, y in (a, b):
                    body = story.format(
                        place=place,
                        things=things,
                        p=p,
                        q=q,
                        start=_NUMBERS[start],
                        x=_NUMBERS[x],
                        y=_NUMBERS[y],
                    )
                    prompts.append(f"{scene} {body}")
                    partial = start + first * x
                    total = partial + second * y
                    totals.append(total)
                    near.update((total - 1, total + 1, partial))
                others = rng.sample(sorted(near.difference(totals)), 2)
                choices = [_NUMBERS[n] for n in totals + others]
                yield prompts[0], prompts[1], choices, choices[0], choices[1]


_MINIMUM = (
    (
        "At the library, two friends joined a summer reading program that gives out bookmarks for finishing books.",
        "finish",
        "finished",
        "books",
        "Who earns a bookmark?",
    ),
    (
        "At the town fair, two friends tried to win a prize at the ring toss booth.",
        "score",
        "scored",
        "points",
        "Who wins a prize?",
    ),
    (
        "Two neighbors each ordered rolls for a picnic. The local bakery offers a discount on large orders.",
        "order",
        "ordered",
        "rolls",
        "Who gets the discount?",
    ),
    (
        "Two swimmers at the local pool each tried to earn a badge for the number of laps they swam.",
        "swim",
        "swam",
        "laps",
        "Who earns the badge?",
    ),
    (
        "Two volunteers at the community garden hoped to earn a free plant for their hours of work.",
        "work",
        "worked",
        "hours",
        "Who gets a free plant?",
    ),
)

_MAXIMUM = (
    (
        "Two shoppers paid separately at a grocery store that has a special checkout lane for small purchases.",
        "buy",
        "bought",
        "items",
        "Who qualifies for the special lane?",
    ),
    (
        "Two students printed separate reports at a copy shop that offers free printing for short documents.",
        "print",
        "printed",
        "pages",
        "Who gets free printing?",
    ),
    (
        "Two guides each brought guests to a museum that offers a quick tour for small groups.",
        "bring",
        "brought",
        "guests",
        "Who qualifies for the quick tour?",
    ),
    (
        "Two neighbors visited the post office to mail gifts. There is a fast line for small shipments.",
        "send",
        "sent",
        "packages",
        "Who qualifies for the fast line?",
    ),
    (
        "Two visitors each rented a bicycle from a shop that offers a lower rate for short rentals.",
        "rent a bike for",
        "rented a bike for",
        "hours",
        "Who gets the lower rate?",
    ),
)

_RULES = (
    (
        "at least {}",
        "at most {}",
        False,
        (
            "To qualify, you must {rule}. Anyone who meets that requirement qualifies. "
            "This time, {p} {first} and {q} {second}."
        ),
    ),
    (
        "more than {}",
        "fewer than {}",
        True,
        (
            "Here is the rule for deciding who qualifies. You have to {rule}. "
            "{p} {first}, while {q} {second}. Nothing else affects the decision."
        ),
    ),
    (
        "no fewer than {}",
        "no more than {}",
        False,
        (
            "There is just one condition to meet. Each person has to {rule}. "
            "According to the final records, {p} {first} and {q} {second}."
        ),
    ),
    (
        "{} or more",
        "{} or fewer",
        False,
        (
            "The staff checks each person's total separately. You qualify if you {rule}. "
            "In the end, {p} {first}. Meanwhile, {q} {second}."
        ),
    ),
    (
        "over {}",
        "under {}",
        True,
        (
            "A sign explains how to tell whether you qualify. It says you must {rule}. "
            "{p} {first} and {q} {second}. No other conditions apply."
        ),
    ),
)


def _limits(rng):
    # Vary whose result changes and balance all four outcomes on both sides.
    plans = [
        (other_passes, pass_first, n % 2)
        for n in range(25)
        for other_passes in (True, False)
        for pass_first in (True, False)
    ]
    rng.shuffle(plans)
    for direction, scenes in ((1, _MINIMUM), (-1, _MAXIMUM)):
        for context, template in product(scenes, _RULES):
            scene, verb, past, unit, question = context
            minimum, maximum, strict, text = template
            limit = minimum if direction == 1 else maximum
            for change_rule, (p, q) in enumerate(_casts(rng, 2)):
                other_passes, pass_first, reverse = plans.pop()
                options = [f"{p} only", f"{q} only", "both", "neither"]
                # Move the rule or one person's total across the boundary.
                edge = rng.randint(6, 13)
                cutoff = edge - direction * strict
                delta = direction * rng.randint(1, 2)
                fixed = edge + direction * rng.randint(2, 4) * (
                    1 if other_passes else -1
                )
                good = (cutoff, edge)
                bad = (cutoff + delta, edge) if change_rule else (cutoff, edge - delta)
                prompts = []
                for bound, moving in (good, bad):
                    a, b = (fixed, moving) if reverse else (moving, fixed)
                    story = text.format(
                        rule=f"{verb} {limit.format(_NUMBERS[bound])} {unit}",
                        p=p,
                        first=f"{past} {_NUMBERS[a]} {unit}",
                        q=q,
                        second=f"{past} {_NUMBERS[b]} {unit}",
                    )
                    prompts.append(f"{scene} {story} {question}")
                yes = options[2] if other_passes else options[reverse]
                no = options[1 - reverse] if other_passes else options[3]
                if pass_first:
                    yield prompts[0], prompts[1], options, yes, no
                else:
                    yield prompts[1], prompts[0], options, no, yes


def items(seed: int):
    """Yield a deterministic shuffle with balanced answer positions per family."""
    rng = Random(seed)
    records = []
    families = (
        ("exchange", _exchange),
        ("matching", _matching),
        ("supplies", _supplies),
        ("limits", _limits),
    )
    extras = [1, 2, 3, rng.randint(1, 3)]
    rng.shuffle(extras)
    for (family, generate), extra in zip(families, extras, strict=True):
        # Eight full cycles of nonzero shifts, plus one extra permutation.
        shifts = [1, 2, 3] * 8 + [extra]
        positions = [(i, (i + shift) % 4) for shift in shifts for i in range(4)]
        rng.shuffle(positions)
        for (i, j), (a, b, choices, x, y) in zip(positions, generate(rng), strict=True):
            options = [choice for choice in choices if choice not in (x, y)]
            rng.shuffle(options)
            for index, answer in sorted(((i, x), (j, y))):
                options.insert(index, answer)
            records.append(
                {
                    "family": family,
                    "options": options,
                    "a": a + "\nAnswer:",
                    "b": b + "\nAnswer:",
                    "i": i,
                    "j": j,
                }
            )
    rng.shuffle(records)
    yield from records
