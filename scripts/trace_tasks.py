# SPDX-License-Identifier: Apache-2.0
"""Build search, join and missing-link supervision from annotated facts."""

import re
from dataclasses import dataclass

from bridge_lookup import span
from bridge_tasks import hotpot, prompt
from evidence_tasks import Pair, answer_prompt


@dataclass(frozen=True)
class Lesson:
    kind: str
    rows: tuple[tuple[str, str], tuple[str, str]]

    def tasks(self, mode):
        if mode != "positive":
            raise ValueError("expected two positive tasks")
        return self.rows


def contains(text, phrase):
    return bool(re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", text, re.IGNORECASE))


@dataclass(frozen=True)
class Chain:
    question: str
    link: str
    answer: str
    first: str
    last: str
    distractors: tuple[str, ...]

    def view(self, rng, *, break_link):
        """Remove one edge, keeping the answer literal visible on broken-link trials."""
        distractor, replacement = rng.sample(self.distractors, 2)
        lines = [self.first, self.last, distractor]
        order = rng.sample(range(3), 3)
        positive = tuple(lines[i] for i in order)
        lines[0 if break_link else 1] = replacement
        negative = tuple(lines[i] for i in order)
        return Pair(
            "link" if break_link else "end",
            positive,
            self.question,
            order.index(1),
            (self.answer,),
            negative,
            self.question,
        )

    def follow(self, rng):
        # Independent prompts: the terminal text is unavailable at search time.
        noise = rng.choice(self.distractors)
        prefix = [self.first, noise]
        rng.shuffle(prefix)
        texts = [*prefix, self.last]
        rng.shuffle(texts)
        return Lesson(
            "hotpot",
            (
                (prompt(self.question, "\n".join(prefix), "Search"), self.link),
                (answer_prompt(texts, self.question), self.answer),
            ),
        )


def chain(row):
    """Take only annotated HotpotQA sentences with an explicit directional join."""
    steps = list(hotpot(row))
    if len(steps) != 3:
        return None
    (_, anchor), (_, link), (_, answer) = steps
    question = row["question"].strip()
    if not span(anchor, question) or span(link, question) or contains(question, answer):
        return None
    facts = row["supporting_facts"]
    support = set(zip(facts["title"], facts["sent_id"], strict=True))
    docs = row["context"]
    first, last, alternatives = [], [], []
    for title, lines in zip(docs["title"], docs["sentences"], strict=True):
        for i, text in enumerate(lines):
            body = text.strip()
            if not body or "\n" in body:
                continue
            line = f"[{title}] {body}"
            if (title, i) in support:
                if title == anchor and span(link, body) and not contains(line, answer):
                    first.append(line)
                if title == link and contains(body, answer) and not contains(line, anchor):
                    last.append(line)
            elif not contains(line, answer) and not contains(line, link):
                alternatives.append(line)
    if not first or not last or len(set(alternatives)) < 2:
        return None
    # Prefer alternatives mentioning the question terms over unrelated negatives.
    terms = set(re.findall(r"\w{4,}", question.casefold()))

    def overlap(line):
        return len(terms.intersection(re.findall(r"\w+", line.casefold())))

    foils = sorted(dict.fromkeys(alternatives), key=overlap, reverse=True)[:6]
    return Chain(question, link, answer, first[0], last[0], tuple(foils))


FIELDS = (
    ("tray capacity", "sheets"),
    ("warranty period", "months"),
    ("cable length", "cm"),
    ("display size", "inches"),
    ("archive limit", "files"),
    ("package weight", "grams"),
    ("service interval", "days"),
    ("buffer size", "MB"),
)


def manuals(rng, *, verify):
    """Counterfactual siblings: swap the specifications, not the product names."""
    while True:
        brand = rng.choice(("Alto", "Beryl", "Cobalt", "Dale", "Eska", "Flint", "Grove"))
        name = f"{brand} {rng.choice('BCFJLMNTV')}{rng.randrange(10, 999)}"
        sibling = name + rng.choice(("X", "A", " Plus", " Pro"))
        if rng.randrange(2):
            name, sibling = sibling, name
        (field, unit), (other, other_unit) = rng.sample(FIELDS, 2)
        a, b, c, d = rng.sample(range(2, 501), 4)
        q = rng.choice(
            ("What is the {f} for {n}?", "What {f} does the {n} have?", "For {n}, what is the {f}?")
        ).format(n=name, f=field)
        template = rng.choice(
            (
                "The {f} for {n} is {x} {u}.",
                "{n} has a {f} of {x} {u}.",
                "{n} specifications: {f}, {x} {u}.",
            )
        )
        order = rng.sample(range(3), 3)
        rows = []
        for x, y in ((a, b), (b, a)):
            lines = [
                template.format(f=field, n=name, x=x, u=unit),
                template.format(f=field, n=sibling, x=y, u=unit),
                template.format(f=other, n=name, x=c, u=other_unit),
            ]
            positive = tuple(lines[i] for i in order)
            answer = f"{x} {unit}"
            if verify:
                lines[0] = template.format(f=other, n=sibling, x=d, u=other_unit)
                yield Pair(
                    "sibling",
                    positive,
                    q,
                    order.index(0),
                    (answer,),
                    tuple(lines[i] for i in order),
                    q,
                )
            else:
                rows.append((answer_prompt(positive, q), answer))
        if not verify:
            yield Lesson("swapped", tuple(rows))
