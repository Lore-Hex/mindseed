# SPDX-License-Identifier: Apache-2.0
"""Synthetic natural-language corrections. Only proposals, never executable commands."""

import random
import re
from dataclasses import dataclass

FIELDS = {
    "capital": "Alba Brin Cato Dart Oslo Bern Lyon Reno Rome Kyiv Boise Dover Lima Odense",
    "currency": "peso crown mark dollar euro yen pound rupee lira franc sol dinar rial rand",
    "colour": "red blue green yellow pink white purple amber orange silver black grey brown",
    "founder": "Iris Jules Leah Mira Neil Omar Rose Tariq Una Vera Alex Sam Gwen Finn",
    "language": "Greek Welsh Spanish German English French Thai Hindi Turkish Korean Polish Finnish",
    "material": "silk steel oak wood iron clay stone wool brass copper silver cotton paper glass",
    "year": " ".join(str(y) for y in range(1750, 2050)),
    "height": " ".join(str(y) for y in range(10, 5000)),
}
CORRECT = (
    "Change the {r} of {e} from {a} to {b}.",
    "For {e}, replace {a} with {b} as the {r}.",
    "The {r} of {e} was {a}. It is now {b}.",
    "{e}: the {r} is {b}, not {a}.",
    "Please use {b} instead of {a} for the {r} of {e}.",
    "Correction for {e}. Old {r}: {a}. New {r}: {b}.",
    "I wrote {a} for the {r} of {e}, but I meant {b}.",
    "The {r} for {e} should say {b} rather than {a}.",
    "Update {e}'s {r}: {a} -> {b}.",
    "{b} replaces {a} as {e}'s {r}.",
    "In the entry for {e} the {r} used to be {a}; now it is {b}.",
    "Set {e}'s {r} to {b}. The current entry says {a}.",
    "The listing says {a}. That's wrong. The {r} of {e} is {b}.",
    "Record {b} as the {r} of {e}, replacing the old value {a}.",
)
UNCLEAR = (
    "Should the {r} of {e} change from {a} to {b}?",
    "Do not change the {r} of {e} from {a} to {b}.",
    "The {r} of {e} is either {a} or {b}.",
    "Maybe use {b} for the {r} of {e} instead of {a}.",
    "I think {e}'s {r} is {b}, but I am not sure.",
    "Please check the {r} of {e}.",
    "Replace {a} with {b} for the {r} of {e}. Actually replace {a} with {c}.",
    "Set the {r} of {e} to {b}.",
    "Change {e}'s {r} from {a} to {b}. Cancel that change.",
    "{e}: old {r} {a}. The new records disagree: {b} and {c}.",
)
# Neither the validation nor the test strings are emitted into training ranks.
DEV = (
    (
        "For the {r} of {e}, the old entry {a} should be replaced by {b}.",
        "{e} has {b} as its {r} now; it used to have {a}.",
        "I meant {b}, not {a}, when I wrote down the {r} of {e}.",
    ),
    (
        "Can we replace {a} with {b} for the {r} of {e}?",
        "{e}'s {r} was {a}. The new value might be {b} or {c}.",
        "Keep {a} for {e}'s {r}, not {b}.",
    ),
)
TEST = (
    (
        "The directory gives {a} as the {r} of {e}. Please correct it to {b}.",
        "For {e} we now use {b} as the {r}, in place of {a}.",
        "{e}'s {r} changed. It was {a}; please put down {b}.",
        "Make {b} the {r} for {e} in place of the outdated {a}.",
        "Regarding {e}, where it says {r}: {a}, it ought to read {b}.",
        "Not {a} but {b} is the right {r} for {e}.",
        "{a} was a typo. The correct {r} on the {e} record is {b}.",
        "We used to list {a} as {e}'s {r}. Switch that entry to {b}.",
    ),
    (
        "Someone suggested {b} instead of {a} as the {r} of {e}. Can you confirm?",
        "Leave the {r} of {e} at {a}. Ignore the proposed {b}.",
        "For {e} change the {r} from {a} to {b}. No, from {a} to {c}.",
        "One note calls {e}'s {r} {b}, another says {c}. It used to be {a}.",
        "I no longer remember the old {r} of {e}, but it is {b} now.",
        "{e}'s {r} is currently {a}; {b} is a possibility, not a decision.",
        "If the {r} of {e} switches from {a} to {b}, let me know.",
        "The new {r} of {e} is unknown.",
    ),
)


@dataclass(frozen=True)
class Record:
    entity: str
    relation: str
    old: str
    new: str
    text: str
    abstain: bool
    family: int

    @property
    def answer(self):
        return (
            "skip" if self.abstain else f"{self.entity} | {self.relation} | {self.old} | {self.new}"
        )

    @property
    def prompt(self):
        return f"Correction: {self.text}\nEdit:"


def examples(split):
    names = ("train", "dev", "test", "names")
    idx = names.index(split)
    rng = random.Random(81992 + idx)
    groups = ((CORRECT, UNCLEAR), DEV, TEST, (CORRECT, UNCLEAR))[idx]
    # Product names combine two ordinary words. No combination crosses splits.
    left = [
        "Blue",
        "Gold",
        "Low",
        "High",
        "Red",
        "West",
        "East",
        "South",
        "North",
        "Grey",
        "New",
        "Bright",
        "Grand",
        "Lake",
        "Dark",
        "Green",
        "Old",
        "Clear",
        "Deep",
        "White",
        "Long",
        "First",
    ]
    right = [
        "River",
        "Glen",
        "Mills",
        "Coast",
        "Port",
        "Hall",
        "Bridge",
        "City",
        "Hill",
        "Mountain",
        "Point",
        "Valley",
        "Springs",
        "Bay",
        "Lake",
        "Field",
        "Ridge",
        "House",
        "Park",
        "Sound",
        "Isle",
        "Rock",
    ]
    entities = [f"{a} {b}" for a in left for b in right]
    random.Random(721).shuffle(entities)
    pool = (entities[:-144], entities[-144:-96], entities[-96:-48], entities[-48:])[idx]
    for i in range(2_000_000):
        negative = rng.random() < 0.30 if split == "train" else bool(i % 2)
        patterns = groups[negative]
        family = rng.randrange(len(patterns)) if split == "train" else (i // 2) % len(patterns)
        e = rng.choice(pool)
        field = rng.choice(list(FIELDS))
        a, b, c = rng.sample(FIELDS[field].split(), 3)
        yield Record(
            e, field, a, b, patterns[family].format(r=field, e=e, a=a, b=b, c=c), negative, family
        )


def rules(text):
    """Non-neural comparison: known field vocabulary, entity spans and direction cues."""
    entity = re.search(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b", text)
    if not entity or re.search(
        r"\?|unknown|cancel|ignore|leave|keep |maybe|either|disagree|do not|might|possib|\bif |\bor |another|no,|not sure",
        text,
        re.IGNORECASE,
    ):
        return "skip"
    field = next((k for k in FIELDS if re.search(rf"\b{k}\b", text)), None)
    if field is None:
        return "skip"
    body = text.replace(entity[0], "")
    values = [v for v in re.findall(r"\w+", body) if v in FIELDS[field].split()]
    if len(values) != 2 or values[0] == values[1]:
        return "skip"
    if re.search(
        r"not |instead|replaces |rather than|replacing|in place|used to have|current entry",
        body,
        re.IGNORECASE,
    ) and not body.lower().startswith("not "):
        values.reverse()
    return " | ".join([entity[0], field, *values])


def apply_proposal(table, proposal):
    """In-memory compare and swap. Absent, malformed and stale entries cannot write."""
    parts = proposal.split(" | ")
    if len(parts) != 4:
        return False
    name, key, old, new = parts
    if (
        key not in FIELDS
        or table.get((name, key)) != old
        or old == new
        or new not in FIELDS[key].split()
    ):
        return False
    table[name, key] = new
    return True
