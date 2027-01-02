# SPDX-License-Identifier: Apache-2.0
"""Recover each gold answer from the English alone, without the generator's keys."""

import hashlib
import json
import re
import unittest
from collections import Counter
from itertools import permutations
from pathlib import Path

from focus_generalization import items


def routing(text):
    code = re.search(r"has ticket code (\d+)", text)[1]
    key = dict(re.findall(r"(\d+) means (\w+)", text))
    staff = re.findall(r"(\w+) runs the (\w+) desk", text)
    (answer,) = [person for person, color in staff if color == key[code]]
    return answer, {person for person, _ in staff}


def amenities(text):
    names = set(re.split(", | and ", re.search(r"named ([^.]+)", text)[1]))
    available = {
        feature: {a, b} for a, b, feature in re.findall(r"Only (\w+) and (\w+) have ([^.]+)", text)
    }
    matches = names.copy()
    for clause in re.search(r"We need one ([^.]+)", text)[1].split(" and "):
        mode, feature = clause.split(" ", 1)
        group = available[feature]
        matches &= {"with": group, "without": names - group}[mode]
    (answer,) = matches
    return answer, names


def schedule(text):
    adjacent = re.findall(r"(\w+) goes immediately (before|after) (\w+)", text)
    a, relation, b = re.search(r"(\w+) goes (earlier|later) than (\w+)", text).groups()
    names = {a, b} | {name for x, _, y in adjacent for name in (x, y)}
    slot = ["first", "second", "third", "fourth"].index(re.search(r"Who goes (\w+)", text)[1])

    def valid(order):
        if (order.index(a) < order.index(b)) != (relation == "earlier"):
            return False
        return all(
            order.index(y) - order.index(x) == (1 if rel == "before" else -1)
            for x, rel, y in adjacent
        )

    (solution,) = filter(valid, permutations(names))
    return solution[slot], names


def packing(text):
    stock, reserved, size = (
        int(re.search(verb + r" (\d+)", text)[1]) for verb in ("has", "sets aside", "holds")
    )
    return str((stock - reserved) // size), None


SOLVERS = {"routing": routing, "amenities": amenities, "schedule": schedule, "packing": packing}
NOISE = {
    "routing": r"group of \d+",
    "amenities": r"available at \d+ pm",
    "schedule": r"lasts \d+ minutes",
    "packing": r"price per \w+ is \$\d+",
}


class TestPairs(unittest.TestCase):
    def check_pair(self, row):
        self.assertIs(type(row), dict)
        self.assertEqual(set(row), {"family", "a", "b", "options", "i", "j"})
        family, options = row["family"], row["options"]
        self.assertIs(type(family), str)
        self.assertIs(type(options), list)
        self.assertEqual(len(options), 4)
        self.assertEqual(len(set(options)), 4)
        for s in options:
            self.assertRegex(s, r"\A[A-Za-z0-9]{1,12}\Z")
        if family == "packing":
            self.assertTrue(all(s.isdecimal() and int(s) > 0 for s in options))
        self.assertNotEqual(row["i"], row["j"])
        for side, key in (("a", "i"), ("b", "j")):
            text, index = row[side], row[key]
            self.assertIs(type(index), int)
            self.assertIn(index, range(4))
            self.assertRegex(text, r"\A[ -~]+\?\nAnswer:\Z")
            self.assertLessEqual(len(text.split()), 75)
            self.assertRegex(text, NOISE[family])
            self.assertNotIn("sets aside 1 ", text)
            answer, candidates = SOLVERS[family](text)
            self.assertEqual(options[index], answer)
            if candidates is not None:
                self.assertEqual(set(options), candidates)

        a, b = row["a"], row["b"]
        self.assertEqual(a.rsplit(". ", 1)[1], b.rsplit(". ", 1)[1])
        words = zip(a.split(" "), b.split(" "), strict=True)
        self.assertEqual(sum(x != y for x, y in words), 1)

    def test_corpus(self):
        for seed in (0, 1, 47, 572181609039):
            with self.subTest(seed=seed):
                rows = list(items(seed))
                self.assertEqual(len(rows), 400)
                self.assertEqual(len({row[s] for row in rows for s in ("a", "b")}), 800)
                self.assertEqual(Counter(t["family"] for t in rows), dict.fromkeys(SOLVERS, 100))
                changes = Counter((t["i"], t["j"]) for t in rows)
                self.assertEqual(Counter(changes.values()), {33: 8, 34: 4})
                for n, row in enumerate(rows):
                    with self.subTest(n=n, family=row["family"]):
                        self.check_pair(row)
                for family in SOLVERS:
                    group = [t for t in rows if t["family"] == family]
                    for key in ("i", "j"):
                        self.assertEqual(
                            Counter(t[key] for t in group), dict.fromkeys(range(4), 25)
                        )
                    transitions = Counter((t["i"], t["j"]) for t in group)
                    self.assertEqual(set(transitions), set(permutations(range(4), 2)))
                    self.assertEqual(set(transitions.values()), {8, 9})

    def test_seed(self):
        original = list(items(572181609039))
        self.assertNotEqual(original, list(items(0)))
        self.assertEqual(original, list(items(572181609039)))

    def test_published_grades(self):
        data = Path(__file__).resolve().parents[1] / "data"
        published = json.loads((data / "focus1b/pairs.json").read_bytes())
        rows = list(items(572181609039))
        signature = hashlib.sha256(
            json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        for model in published["models"]:
            self.assertEqual(model["exam_sha256"], signature)
            digits = model["predictions"]
            self.assertRegex(digits, r"\A[0-3]{800}\Z")
            grades = published["report"]["models"][model["recipe"]]
            for family, grade in {**grades["by_family"], None: grades["overall"]}.items():
                counts = Counter()
                for i, row in enumerate(rows):
                    if family is not None and family != row["family"]:
                        continue
                    a, b = map(int, digits[2 * i : 2 * i + 2])
                    counts["flips"] += a != b
                    counts["individual_correct"] += (a == row["i"]) + (b == row["j"])
                    counts["both_correct"] += a == row["i"] and b == row["j"]
                for field, value in counts.items():
                    self.assertEqual(value, grade[field])


if __name__ == "__main__":
    unittest.main()
