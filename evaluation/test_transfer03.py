# SPDX-License-Identifier: Apache-2.0
"""Run with python3 -B test_transfer03.py. Solvers receive prose only."""

import json
import re
import unittest
from collections import Counter
from hashlib import sha256
from itertools import permutations
from pathlib import Path

from transfer03 import items

SEED = 851973062741
SOURCE_SHA256 = "22bd7f99262568f118d700fc64a1ea52d2a49a3a0d32d265f5ca416e3f1f0a8f"
RECORDS_SHA256 = "0f64d1a66b87671aab68005fa32e8bc32e8b17d7d643fcb76473677384c1ae06"


def require(condition, detail):
    if not condition:
        raise AssertionError(detail)


def one(values):
    (value,) = values
    return value


def solve_trades(context, question):
    # Trace only the queried item, reversing time if given the final holder.
    lines = context.split("These are the only trades. ")[1].split(". ")
    trades = []
    for line in lines:
        names = one(
            re.findall(r"(\w+) (?:and (\w+) (?:swap|trade)|(?:swaps|trades) with (\w+))$", line)
        )
        pair = set(names) - {""}
        require(len(pair) == 2, line)
        trades.append(pair)
    roster = set.union(*trades)
    require(len(roster) == 4 and 3 <= len(trades) <= 6, trades)
    who = one(set(re.findall(r"\w+", question)) & roster)
    if question.startswith(("Who brought", "Whose original", "Who started")):
        trades.reverse()
    else:
        require(
            question.startswith(("Who ends", "Which player finishes", "After the last")), question
        )
    for pair in trades:
        if who in pair:
            who = one(pair - {who})
    return who, roster


def minutes(clock):
    h, m, period = one(re.findall(r"^(\d+):(\d\d) (AM|PM)$", clock))
    require(1 <= int(h) <= 12 and 0 <= int(m) < 60, clock)
    return (int(h) % 12 + (12 if period == "PM" else 0)) * 60 + int(m)


def solve_rides(context, question):
    # Build a timetable and test individual trips, without any rounding formula.
    clock = r"(\d+:\d\d [AP]M)"
    first = one(
        re.findall(
            r"(?:Starting at |leaves the [a-z ]+ at |begins with a [a-z ]+ at )" + clock, context
        )
    )
    times = re.findall(clock, context)
    times.remove(first)
    reference = minutes(one(times))
    gap = one(re.findall(r"(?:every|intervals of) (\d+) minutes", context))
    durations = re.findall(r"(\S+) minutes\b", context)
    durations.remove(gap)
    require(len(durations) == 2, durations)
    names = [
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
    numbers = {name: value for value, name in enumerate(names)}
    numbers.update(thirty=30, forty=40)
    elapsed = sum(
        int(d) if d.isdigit() else sum(numbers[w] for w in d.split("-")) for d in durations
    )
    trips = range(minutes(first), 24 * 60, int(gap))
    if re.search(r"\b(first|earliest)\b", question):
        require("before departure" in context and "walk" in context.lower(), context)
        best = min(t for t in trips if t >= reference + elapsed)
    else:
        require(re.search(r"\b(last|latest)\b", question), question)
        require("last stop" in context and "work" in context, context)
        best = max(t for t in trips if t + elapsed <= reference)

    def display(t):
        hour = (t // 60 - 1) % 12 + 1
        return f"{hour}:{t % 60:02d} " + ("PM" if t >= 720 else "AM")

    return display(best), {display(t) for t in trips}


def solve_shelves(context, question):
    # Translate complete English relations to signed distances on the shelf.
    relations = {
        "is next to": {-1, 1},
        "is adjacent to": {-1, 1},
        "isn't next to": {-3, -2, 2, 3},
        "isn't adjacent to": {-3, -2, 2, 3},
        "sits farther left than": {-3, -2, -1},
        "sits farther right than": {1, 2, 3},
        "is somewhere to the left of": {-3, -2, -1},
        "is somewhere to the right of": {1, 2, 3},
        "is immediately to the left of": {-1},
        "is immediately to the right of": {1},
        "sits directly to the left of": {-1},
        "sits directly to the right of": {1},
        "is exactly two positions away from": {-2, 2},
        "is exactly three positions away from": {-3, 3},
        "sits exactly two places away from": {-2, 2},
        "sits exactly three places away from": {-3, 3},
    }
    clues = []
    for sentence in context.split(". "):
        if sentence.startswith("The ") and " fill four consecutive " not in sentence:
            a, noun, relation, b = one(re.findall(r"^The (\w+) (\w+) (.+) the (\w+) \2$", sentence))
            require(noun + "s" in context.split(". ")[0], sentence)
            clues.append((a, b, relations[relation]))
    colors = {color for a, b, _ in clues for color in (a, b)}
    require(len(colors) == 4 and len(clues) in (3, 4), clues)
    row = one(
        layout
        for layout in permutations(sorted(colors))
        if all(layout.index(a) - layout.index(b) in allowed for a, b, allowed in clues)
    )
    rank = one(re.findall(r"first|second|third|fourth", question))
    if one(re.findall(r"from the (left|right)", question)) == "right":
        row = row[::-1]
    return row[["first", "second", "third", "fourth"].index(rank)], colors


def solve_kits(context, question):
    require("brand" in question and context.split()[0] in question.split(), question)
    contents, costs = {}, {}
    sentences = context.split(". ")
    for line in sentences:
        match = re.fullmatch(
            r"(\w+)(?: costs \$(\d+) and)? (?:includes|contains|comes with) (.*)", line
        )
        if match:
            brand, price, listing = match.groups()
            goods = re.split(r", | and ", listing)
            require(2 <= len(goods) == len(set(goods)) <= 5, goods)
            contents[brand] = set(goods)
            if price:
                costs[brand] = int(price)
    require(len(contents) == 4, contents)
    constraint = one(s for s in sentences if re.search(r" (?:must|has to|needs to) ", s))
    inventory = set.union(*contents.values())
    terms = [word for word in constraint.split() if word in inventory]
    require(len(terms) == len(set(terms)) == 2, constraint)
    pair = set(terms)

    def eligible(goods):
        count = len(goods & pair)
        if "neither" in constraint or "exclude both" in constraint:
            return count == 0
        if "exactly one" in constraint or "either" in constraint:
            return count == 1
        if "at least one" in constraint or "or both" in constraint:
            return count > 0
        if "but not" in constraint or "leave out" in constraint:
            return goods & pair == {terms[0]}
        require("contain both" in constraint or "as well as" in constraint, constraint)
        return count == 2

    qualified = [brand for brand, goods in contents.items() if eligible(goods)]
    if "cheapest" in context or "lowest price" in context:
        require(costs.keys() == contents.keys(), costs)
        values = costs
        best = min
    else:
        require(not costs, context)
        values = {brand: len(goods) for brand, goods in contents.items()}
        best = max if one(re.findall(r"\b(most|fewest)\b", context)) == "most" else min
    target = best(values[brand] for brand in qualified)
    return one(brand for brand in qualified if values[brand] == target), set(contents)


SOLVERS = {
    "trades": solve_trades,
    "rides": solve_rides,
    "shelves": solve_shelves,
    "kits": solve_kits,
}


def split_prompt(prompt):
    require(prompt.isascii() and re.fullmatch(r"[^?\n]+\?\nAnswer:", prompt), prompt)
    return prompt.splitlines()[0].rsplit(". ", 1)


class Transfer03Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = list(items(SEED))

    def test_frozen_source(self):
        source = Path(__file__).with_name("transfer03.py").read_bytes()
        self.assertEqual(sha256(source).hexdigest(), SOURCE_SHA256)

    def test_frozen_generation(self):
        self.assertEqual(self.records, list(items(SEED)))
        payload = json.dumps(self.records, sort_keys=True, separators=(",", ":")).encode("ascii")
        self.assertEqual(sha256(payload).hexdigest(), RECORDS_SHA256)

    def test_positions(self):
        self.assertEqual(len(self.records), 400)
        self.assertEqual(Counter(p["family"] for p in self.records), {f: 100 for f in SOLVERS})
        for family in SOLVERS:
            subset = [p for p in self.records if p["family"] == family]
            for key in ("i", "j"):
                self.assertEqual(Counter(p[key] for p in subset), {i: 25 for i in range(4)})
            changes = Counter((p["i"], p["j"]) for p in subset)
            self.assertEqual(set(changes), set(permutations(range(4), 2)))
            self.assertEqual(sorted(changes.values()), [8] * 8 + [9] * 4)

    def test_pair_contract(self):
        seen = set()
        for number, row in enumerate(self.records):
            with self.subTest(pair=number):
                self.assertIs(type(row), dict)
                self.assertEqual(set(row), {"family", "a", "b", "options", "i", "j"})
                self.assertIn(row["family"], SOLVERS)
                choices = row["options"]
                self.assertIs(type(choices), list)
                self.assertEqual(len(choices), 4)
                self.assertEqual(len(set(choices)), 4)
                for text in choices:
                    self.assertIs(type(text), str)
                    self.assertTrue(text.isascii() and 1 <= len(text.split()) <= 3)
                    self.assertRegex(text, r"^(?:[a-zA-Z]{2,}|\d{1,2}:\d{2} [AP]M)$")
                for key in ("i", "j"):
                    self.assertIs(type(row[key]), int)
                    self.assertIn(row[key], range(4))
                self.assertNotEqual(row["i"], row["j"])

                for prompt in (row["a"], row["b"]):
                    self.assertIs(type(prompt), str)
                    self.assertNotIn(prompt, seen)
                    seen.add(prompt)
                    context, question = split_prompt(prompt)
                    self.assertGreaterEqual(len(context.split()), 48)
                    self.assertLessEqual(len(prompt.split()), 100)
                    self.assertGreaterEqual(len(question.split()), 4)
                    self.assertNotRegex(prompt, r"\b(?:[A-D][.)]|[Oo]ptions:|[Cc]hoices:)")
                left, qa = split_prompt(row["a"])
                right, qb = split_prompt(row["b"])
                self.assertEqual(qa, qb)
                # A changed token must be a word, not punctuation or whitespace.
                word = r"[A-Za-z]+(?:['-][A-Za-z]+)*"
                a, b = (re.split(f"({word})", s) for s in (left, right))
                self.assertEqual(a[::2], b[::2])
                self.assertIn(sum(x != y for x, y in zip(a, b)), (1, 2))

    def test_every_answer_from_prose(self):
        for number, row in enumerate(self.records):
            solve = SOLVERS[row["family"]]
            for side, key in (("a", "i"), ("b", "j")):
                with self.subTest(pair=number, family=row["family"], side=side):
                    # Commit to an answer before inspecting any choices or label.
                    answer, universe = solve(*split_prompt(row[side]))
                    options = row["options"]
                    self.assertEqual(answer, options[row[key]])
                    if row["family"] == "rides":
                        trips = sorted(map(minutes, universe))
                        indices = sorted(trips.index(minutes(opt)) for opt in options)
                        self.assertEqual(indices, list(range(indices[0], indices[0] + 4)))
                    else:
                        self.assertEqual(set(options), universe)


if __name__ == "__main__":
    unittest.main()
