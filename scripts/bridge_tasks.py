# SPDX-License-Identifier: Apache-2.0
"""Public two-link worlds and text-only supervision for an offline reader."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Relation:
    subject: list[str]
    middle: list[str]
    target: list[str]
    first: str
    second: str
    direct: str
    indirect: str
    reverse: str


# Each row relates a person, a uniquely named object, and a third entity. Sample
# the three columns independently. Position, entity frequency and labels cannot
# be used as a fixed join key.
PEOPLE = ["Aaron", "Abigail", "Adam", "Adrian", "Albert", "Amy", "Andrea", "Andrew", "Arthur", "Ava", "Bella", "Ben", "Betty", "Blake", "Brian", "Caleb", "Cameron", "Carl", "Carlos", "Carol", "Charles", "Chris", "Clara", "Colin", "Dana", "Daniel", "Diana", "Dylan", "Edward", "Elena", "Emma", "Eric", "Eva", "Evelyn", "Felix", "Fiona", "Frank", "Fred", "Gabriel", "Grace", "Hannah", "Harry", "Helen", "Henry", "Ian", "Irene", "Jack", "Jane", "Jason", "Jean", "Joan", "Joel", "Joseph", "Julia", "Karen", "Kate", "Kevin", "Laura", "Leo", "Lily", "Lisa", "Lucy", "Luke", "Maria", "Mark", "Martin", "Max", "Mia", "Mike", "Nina", "Noah", "Oliver", "Oscar", "Owen", "Paul", "Peter", "Rachel", "Ray", "Richard", "Robert", "Rose", "Ryan", "Sarah", "Simon", "Sophia", "Steve", "Susan", "Thomas", "Victor", "William", "Zoe"]
PLACES = ["Boston", "Paris", "Chicago", "Denver", "Lisbon", "Rome", "Tokyo", "Lima", "Sydney", "Dallas", "Brussels", "Oxford", "Madrid", "Seattle", "Miami", "Toronto", "Austin", "Milan", "Berlin", "Cairo", "London", "Moscow", "Dublin", "Phoenix", "Osaka", "Beijing", "Geneva", "Atlanta", "Bristol", "Athens", "Delhi", "Florence", "Oslo", "Vienna", "Prague", "Montreal", "Portland", "Houston", "Warsaw", "Vancouver"]
THINGS = ["pencil", "pen", "key", "map", "coin", "letter", "stamp", "photo", "book", "spoon", "ticket", "badge", "ring", "document", "watch", "compass", "notebook", "camera", "card", "cable", "sensor", "tablet", "radio", "hammer", "violin", "clock", "stone", "bell", "brush", "candle", "cup", "dish", "ribbon", "mirror", "ball", "battery", "bottle"]
COLORS = ["red", "blue", "green", "white", "purple", "silver", "gold", "orange", "pink", "brown", "gray", "yellow", "black"]
LABELS = ["Amber", "Birch", "Cedar", "Delta", "Echo", "Falcon", "Green", "Hill", "Island", "Jade", "Lake", "Maple", "North", "Oak", "Pine", "River", "Sky", "Stone", "Summit", "Valley", "West", "Willow", "Winter", "Star", "Ocean", "Spring", "Orion", "Copper", "Iron", "Forest", "Cloud", "Moon", "East", "King", "Park", "Summer", "Sun", "Mill", "Crown", "Red", "Pearl"]


def named(kind):
    return [f"{name} {kind}" for name in LABELS]


RELATIONS = (
    Relation(
        PEOPLE,
        named("Press"),
        PLACES,
        "{a} works for {b}.|{b} employs {a}.",
        "{b} is based in {c}.|{c} is home to {b}.",
        "Who works for {b}?|Who is employed by {b}?",
        "Who works for the publisher based in {c}?|Whose employer is in {c}?",
        "Where is the employer of {a} based?|Which city hosts the publisher employing {a}?",
    ),
    Relation(
        PEOPLE,
        named("Line"),
        PLACES,
        "{a} rides the {b}.|The {b} has {a} as a passenger.",
        "The {b} stops at {c}.|The train to {c} is the {b}.",
        "Who rides the {b}?|Who is on the {b}?",
        "Who rides the line to {c}?|Which passenger travels to {c}?",
        "Where does the line that {a} rides stop?|Where is {a} headed?",
    ),
    Relation(
        PEOPLE,
        named("School"),
        PLACES,
        "{a} teaches at {b}.|{b} has a teacher named {a}.",
        "{b} is located in {c}.|{c} is the location of {b}.",
        "Who teaches at {b}?",
        "Who teaches at the school in {c}?|Which teacher works in {c}?",
        "Where is the school that employs {a}?|In which city does {a} teach?",
    ),
    Relation(
        PEOPLE,
        named("Hall"),
        THINGS,
        "{a} manages {b}.|The manager of {b} is {a}.",
        "The {c} is in {b}.|{b} displays the {c}.",
        "Who manages {b}?|Who is the manager of {b}?",
        "Who manages the hall with the {c}?|Which manager is responsible for the {c}?",
        "What is on display in the hall managed by {a}?",
    ),
    Relation(
        PEOPLE,
        named("Lab"),
        THINGS,
        "{a} leads {b}.|{b} is run by {a}.",
        "{b} tests the {c}.|The {c} is tested at {b}.",
        "Who leads {b}?|Who runs {b}?",
        "Who leads the lab testing the {c}?|Who runs the lab where the {c} is tested?",
        "What does the lab run by {a} test?",
    ),
    Relation(
        PEOPLE,
        named("Club"),
        PEOPLE,
        "{a} founded {b}.|{b} was set up by {a}.",
        "{c} joined {b}.|{b} admitted {c}.",
        "Who founded {b}?",
        "Who founded the club that {c} joined?",
        "Who joined the club founded by {a}?",
    ),
    Relation(
        PEOPLE,
        named("House"),
        PEOPLE,
        "{a} designed {b}.|{b} was designed by {a}.",
        "{c} lives in {b}.|{b} is the home of {c}.",
        "Who designed {b}?",
        "Who designed the house where {c} lives?",
        "Who lives in the house designed by {a}?",
    ),
    Relation(
        PEOPLE,
        named("Tower"),
        PLACES,
        "{a} built {b}.|{b} was built by {a}.",
        "{b} stands in {c}.|{c} is the site of {b}.",
        "Who built {b}?",
        "Who built the tower in {c}?",
        "Where is the tower built by {a}?",
    ),
    *(
        Relation(
            PEOPLE,
            [f"{color} {obj}" for color in COLORS],
            THINGS,
            "{a} owns the {b}.|The {b} belongs to {a}.|{a} has the {b}.",
            "The {b} holds the {c}.|The {c} is inside the {b}.|The {b} contains the {c}.",
            "Who owns the {b}?|Whose is the {b}?|Who has the {b}?",
            "Who owns the " + obj + " with the {c}?|Who has the " + obj + " holding the {c}?",
            "What is inside the " + obj + " owned by {a}?|What is in {a}'s " + obj + "?",
        )
        for obj in ("box", "case", "locker", "drawer", "truck", "basket")
    ),
)


def prompt(question, evidence="", action="Answer"):
    return (evidence + "\n" if evidence else "") + f"Question: {question}\n{action}:"


def scene(rng, relation, n, *, direct=False, missing=False):
    """Return question, two disjoint evidence sets, first search, bridge and label."""
    sample = rng.sample(relation.subject, n * 2 if relation.subject is relation.target else n)
    targets = sample[n:] or rng.sample(relation.target, n)
    middle = rng.sample(relation.middle, n + 1)
    if rng.randrange(2):
        surnames = rng.sample(LABELS, n)
        sample = [f"{sample[i]} {surnames[i]}" for i in range(n)]
    if rng.randrange(3) == 0:
        middle = [f"{name} {rng.randint(10, 999)}" for name in middle]
    rows = [{"a": sample[i], "b": middle[i], "c": targets[i]} for i in range(n)]
    reverse = not direct and rng.randrange(2)
    template = relation.direct if direct else relation.reverse if reverse else relation.indirect
    question = rng.choice(template.split("|")).format(**rows[0])
    anchor = rows[0]["b" if direct else "a" if reverse else "c"]
    bridge = middle[0]
    answer = rows[0]["c" if reverse else "a"]
    if missing:
        answer = "Not stated."
    facts = []
    for side, template in enumerate((relation.first, relation.second)):
        lines = []
        for i, row in enumerate(rows):
            if missing and i == 0 and side == reverse:
                row = dict(row, b=middle[-1])
            lines.append(rng.choice(template.split("|")).format(**row))
        rng.shuffle(lines)
        facts.append(lines)
    if not reverse:
        facts.reverse()
    return question, facts[0], facts[1], anchor, bridge, answer


def episodes(question, first, second, anchor, bridge, answer):
    """Teach each invocation separately, with only information available so far."""
    yield prompt(question, action="Search"), anchor
    yield prompt(question, first, "Search"), bridge
    yield prompt(question, first + "\n" + second), answer


def examples(rng, kind):
    while True:
        missing = kind == "missing"
        direct = kind == "direct" or (missing and rng.randrange(3) == 0)
        relation = rng.choice(RELATIONS)
        n = rng.choice((2, 2, 3, 3, 4, 5))
        q, first, second, anchor, bridge, answer = scene(
            rng, relation, n, direct=direct, missing=missing
        )
        if kind == "search":
            one = [line for line in first if anchor in line]
            two = [line for line in second if bridge in line]
            if len(one) != 1 or len(two) != 1:
                continue
            # Include distractors and separately train on the exact matches alone.
            if rng.randrange(4):
                one, two = first, second
            yield from episodes(q, " ".join(one), " ".join(two), anchor, bridge, answer)
        else:
            facts = first + second
            if rng.randrange(2):
                rng.shuffle(facts)
            subject = rng.choice(("[Notes] ", "[Records] ", "[Documents] ", ""))
            context = subject + rng.choice((" ", "\n")).join(facts)
            if kind == "join" and rng.randrange(2):
                yield prompt(q, context, "Search"), bridge
            yield prompt(q, context), answer


def hotpot(row):
    """Only use explicit, directional links between two supporting titles."""
    q, ans = row["question"].strip(), row["answer"].strip()
    if row["type"] != "bridge" or not ans or ans.lower() in {"yes", "no"}:
        return
    titles = sorted(set(row["supporting_facts"]["title"]))
    if len(titles) != 2 or any(not re.fullmatch(r"[\w -]{2,48}", t) for t in titles):
        return
    doc = row["context"]
    by_title = dict(zip(doc["title"], doc["sentences"], strict=True))
    for first, second in (titles, titles[::-1]):
        if first not in q or second in q or ans in q:
            continue
        body = [" ".join(by_title.get(t, ())) for t in (first, second)]
        if second in body[0] and ans not in body[0] and ans in body[1]:
            yield from episodes(q, body[0], body[1], first, second, ans)
