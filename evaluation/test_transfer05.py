# SPDX-License-Identifier: Apache-2.0
"""Check the blind exam by solving each English story in isolation."""

import hashlib
import json
import operator
import re
import unittest
from collections import Counter
from itertools import permutations

if __package__:
    from .transfer05 import SEED, items
else:
    from transfer05 import SEED, items


def solve_exchange(prompt):
    facts, focus, question = prompt.rsplit(". ", 2)
    possessions = dict(
        re.findall(
            r"([A-Z][a-z]+) (?:has|holds|starts with|takes|carries|picks up) the ([a-z]+)",
            facts,
        )
    )
    trades = re.findall(
        r"([A-Z][a-z]+) (?:and|trades with|swaps with|exchanges items with) ([A-Z][a-z]+)",
        facts,
    )
    if (
        len(trades) != 2
        or {name for pair in trades for name in pair} != possessions.keys()
    ):
        raise ValueError(f"Unclear trading partners: {facts}")
    for left, right in trades:
        possessions[left], possessions[right] = possessions[right], possessions[left]

    words = set(focus.split())
    if question.startswith("Who "):
        (owner,) = (name for name, thing in possessions.items() if thing in words)
        return owner
    (person,) = words.intersection(possessions)
    return possessions[person]


def solve_matching(prompt):
    facts, clue, _ = prompt.rsplit(". ", 2)
    groups = re.findall(
        r"([A-Z][a-z]+) and ([A-Z][a-z]+) "
        r"(?:both chose|decided on|went for|picked|went with|settled on|selected) "
        r"([^,;.]+)",
        facts,
    )
    if len(groups) != 4:
        raise ValueError(f"Incomplete choices: {facts}")
    first, second = (
        {a, b}
        for a, b, choice in groups
        if re.search(rf"\b{re.escape(choice)}\b", clue)
    )
    (person,) = first & second
    return person


_WORDS = [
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
_NUMBER = "(" + "|".join(_WORDS) + r")\b"


def solve_supplies(prompt):
    (initial,) = re.findall(
        r"(?:there are already|there are|counts|starts out with|plan is to have) "
        + _NUMBER,
        prompt,
        re.IGNORECASE,
    )
    changes = re.findall(
        r"(puts in another|puts in|puts|adds|contributes another|takes out|takes|removes) "
        + _NUMBER,
        prompt,
    )
    if len(changes) != 2:
        raise ValueError(f"Unclear changes: {prompt}")
    goal = "How many more" in prompt
    stock = 0 if goal else _WORDS.index(initial)
    for action, amount in changes:
        n = _WORDS.index(amount)
        stock += -n if action.startswith(("takes", "removes")) else n
    answer = _WORDS.index(initial) - stock if goal else stock
    if answer < 0:
        raise ValueError(f"Negative stock or shortfall: {prompt}")
    return _WORDS[answer]


def solve_limits(prompt):
    comparisons = {
        "at least": operator.ge,
        "no fewer than": operator.ge,
        "or more": operator.ge,
        "at most": operator.le,
        "no more than": operator.le,
        "or fewer": operator.le,
        "over": operator.gt,
        "more than": operator.gt,
        "under": operator.lt,
        "fewer than": operator.lt,
    }
    rule = re.search(r"\b(" + "|".join(comparisons) + r") " + _NUMBER, prompt)
    if rule:
        phrase, bound = rule.groups()
    else:
        (alternative,) = re.findall(_NUMBER + r" (or more|or fewer)\b", prompt)
        bound, phrase = alternative
    counts = re.findall(
        r"([A-Z][a-z]+) (?:finished|scored|ordered|swam|worked|bought|printed|"
        r"brought|sent|rented a bike for) " + _NUMBER,
        prompt,
    )
    if len(counts) != 2:
        raise ValueError(f"Expected two totals: {prompt}")
    qualifying = [
        name
        for name, count in counts
        if comparisons[phrase](_WORDS.index(count), _WORDS.index(bound))
    ]
    if len(qualifying) == 1:
        return qualifying[0] + " only"
    return "both" if qualifying else "neither"


SOLVERS = {
    "exchange": solve_exchange,
    "matching": solve_matching,
    "supplies": solve_supplies,
    "limits": solve_limits,
}


class Transfer05Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = list(items(SEED))

    def test_frozen_exam(self):
        self.assertEqual(SEED, 71245017899)
        self.assertEqual(self.records, list(items(SEED)))
        self.assertNotEqual(self.records, list(items(SEED + 1)))
        encoded = json.dumps(
            self.records, sort_keys=True, separators=(",", ":")
        ).encode()
        self.assertEqual(
            hashlib.sha256(encoded).hexdigest(),
            "6f5dad33ae1fa9767739025c0d7a15c030fe9b8349840933f45c25e2a1753464",
        )

    def test_balance(self):
        self.assertEqual(len(self.records), 400)
        self.assertEqual(
            Counter(row["family"] for row in self.records),
            {family: 100 for family in SOLVERS},
        )
        transitions = Counter((row["i"], row["j"]) for row in self.records)
        self.assertEqual(set(transitions.values()), {33, 34})
        for family in SOLVERS:
            rows = [row for row in self.records if row["family"] == family]
            for side in ("i", "j"):
                self.assertEqual(
                    Counter(row[side] for row in rows), dict.fromkeys(range(4), 25)
                )
            transitions = Counter((row["i"], row["j"]) for row in rows)
            self.assertEqual(set(transitions), set(permutations(range(4), 2)))
            self.assertEqual(set(transitions.values()), {8, 9})

    def test_prompts(self):
        prompts = set()
        for n, row in enumerate(self.records):
            with self.subTest(record=n):
                self.assertEqual(set(row), {"family", "options", "a", "b", "i", "j"})
                self.assertIsInstance(row["options"], list)
                self.assertEqual(len(row["options"]), 4)
                self.assertEqual(len({s.lower() for s in row["options"]}), 4)
                for option in row["options"]:
                    self.assertRegex(option, r"^[A-Za-z]+(?: [A-Za-z]+){0,2}$")
                a, b = row["a"], row["b"]
                for prompt in (a, b):
                    self.assertRegex(prompt, r"^[^?\n]+\. [^?.\n]+\?\nAnswer:\Z")
                    self.assertGreaterEqual(len(prompt.split()) - 1, 45)
                    self.assertLessEqual(len(prompt.split()), 95)
                    self.assertNotIn(prompt.casefold(), prompts)
                    prompts.add(prompt.casefold())
                self.assertEqual(a.rsplit(". ", 1)[1], b.rsplit(". ", 1)[1])
                # Compare punctuation and spacing as well as individual words.
                left, right = (re.split(r"(\w+)", prompt) for prompt in (a, b))
                self.assertEqual(len(left), len(right))
                self.assertEqual(left[::2], right[::2])
                changed = sum(x != y for x, y in zip(left, right, strict=True))
                self.assertEqual(changed, 1)
        self.assertEqual(len(prompts), 800)

    def test_answers_from_english(self):
        for n, row in enumerate(self.records):
            solve = SOLVERS[row["family"]]
            self.assertNotEqual(row["i"], row["j"])
            for side, key in (("a", "i"), ("b", "j")):
                with self.subTest(record=n, side=side, prompt=row[side]):
                    answer = solve(row[side])
                    self.assertIs(type(row[key]), int)
                    self.assertIn(row[key], range(4))
                    self.assertEqual(row["options"][row[key]], answer)


if __name__ == "__main__":
    unittest.main()
