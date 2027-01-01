# SPDX-License-Identifier: Apache-2.0
"""Small deterministic checks."""

import ast
import operator
import re
import sys
import unittest
from fractions import Fraction
from itertools import accumulate, islice
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from blind_curriculum import pairs
from blind_prose import prose_assess, prose_score


def sample(family, count):
    for phase in range(3):
        for key, x, y in islice(pairs(family, phase, 315), count):
            _, subtype, data = key.split(":", 2)
            yield subtype, ast.literal_eval(data), (x, y)


class Curriculum(unittest.TestCase):
    def test_streams(self):
        for family, size in (("execute", 6), ("systems", 5), ("evidence", 4), ("revision", 4)):
            for p in range(3):
                a = pairs(family, p, 17)
                b = pairs(family, p, 17)
                for _ in range(4):
                    block = list(islice(a, size))
                    self.assertEqual(block, list(islice(b, size)))
                    self.assertEqual(len({k.split(":")[1] for k, _, _ in block}), size)
                    missing = 0
                    for _, first, second in block:
                        prompts, answers = [], []
                        for text in (first, second):
                            self.assertTrue(text.isascii() and 270 <= len(text) < 1300)
                            prompt, answer = text.split("\n\n")
                            prompts.append(prompt.split())
                            answers.append(answer)
                            missing += "Undetermined." in answer
                        self.assertNotEqual(*answers)
                        self.assertEqual(len(prompts[0]), len(prompts[1]))
                        self.assertEqual(sum(l != r for l, r in zip(*prompts)), 1)
                    self.assertEqual(missing, 2 if family == "evidence" else 0)
        for args in (("bad", 0, 1), ("execute", 3, 1), ("revision", -1, 1)):
            with self.assertRaises(ValueError):
                next(pairs(*args))

    def test_evidence_from_rendered_documents(self):
        # Reconstruct the winning facts without using the generator's key.
        for _, _, texts in sample("evidence", 24):
            for text in texts:
                prompt, proof = text.split("\n\n")
                question, *docs = prompt.splitlines()
                policy, query = question.split("Follow assignments from ")
                sources = re.findall(r"\b[A-Z][a-z]+\b", policy)
                if policy.startswith(("Use ", "For ")):
                    top, backup = sources[1:3]
                else:
                    backup, top = sources[:2]
                facts = {}
                for doc in docs:
                    ref, name, claim = doc[:-1].split(" ", 2)
                    if name[:-1] not in (top, backup):
                        continue
                    if ", " in claim:
                        subject, detail = claim.split(", ")
                        field, value, unit = detail.split()
                        value = int(value)
                    else:
                        subject, value = re.split(" -> | maps to | is assigned to ", claim)
                        field = "to"
                    if name[:-1] == top or (subject, field) not in facts:
                        facts[subject, field] = value, ref
                node = query.split(" to its")[0]
                refs = []
                while (node, "to") in facts:
                    node, ref = facts[node, "to"]
                    refs.append(ref)
                if (node, "capacity") not in facts:
                    self.assertIn("Undetermined.", proof)
                    self.assertIn("capacity of " + node, proof)
                else:
                    self.assertNotIn("Undetermined.", proof)
                    value, ref = facts[node, "capacity"]
                    refs.append(ref)
                    self.assertIn(f"Capacity: {value} {unit} {ref}", proof)
                    if "unused" in query:
                        used, ref = facts[node, "used"]
                        refs.append(ref)
                        value -= used
                        self.assertIn(f"= {value} {unit}.", proof)
                    if "at least" in query:
                        cut = int(query.split("at least ")[1].split()[0])
                        self.assertIn(" Yes," if value >= cut else " No,", proof)
                self.assertEqual(refs, re.findall(r"\[[A-Z]\]", proof))

    def test_executable(self):
        for tag, args, texts in sample("execute", 42):
            if tag == "stock":
                starts, ops, size = args
                for n in starts:
                    for action, a, b in ops:
                        n += {"in": a * b, "sample": -(n // a), "out": -a * b}[action]
                        self.assertGreaterEqual(n, 0)
                    self.assertTrue(
                        any(f"{n // size} full packs and {n % size} loose." in t for t in texts)
                    )
            elif tag == "sieve":
                lo, hi, mods, a, b = args
                self.assertEqual(sum(a % m != b % m for m in mods), 1)
                for x in (a, b):
                    hits = [n for n in range(lo, hi + 1) if all((n - x) % m == 0 for m in mods)]
                    self.assertEqual(hits, [x])
            elif tag == "urn":
                p, n, x, y, cases = args
                expected = set()
                for a, b, c in cases:
                    num = den = 0
                    for i in range(n + 1):
                        for j in range(n + 1 - i):
                            k = n - i - j
                            if p == 2 and not (j and k):
                                continue
                            weight = comb(a, i) * comb(b, j) * comb(c, k)
                            den += weight
                            if i == x and (p != 1 or j == y):
                                num += weight
                    expected.add(Fraction(num, den))
                self.assertEqual(expected, {Fraction(t[:-1].split()[-1]) for t in texts})

    def test_unique_game_by_enumeration(self):
        for tag, args, texts in sample("systems", 15):
            if tag != "game":
                continue
            moves, a, b = args
            for tolls in (a, b):

                def routes(i, cost, path, moves=moves, tolls=tolls):
                    if i == len(tolls):
                        yield cost, path
                    for d, price in moves:
                        j = i + d
                        if j <= len(tolls):
                            yield from routes(j, cost + price + tolls[j - 1], path + [j])

                best, other, *_ = sorted(routes(0, 0, [0]))
                self.assertLess(best[0], other[0])
                suffix = " -> ".join(map(str, best[1])) + f", costing {best[0]} "
                self.assertTrue(any(suffix in t for t in texts))

    def test_revision(self):
        for tag, args, texts in sample("revision", 20):
            for text in texts:
                problem, answer = text.split("\n\n")
                if tag == "audit":
                    n = args[0]
                    correct = []
                    for op, x in re.findall(r"([+*-]) (\d+)", problem.splitlines()[1]):
                        n = {"+": operator.add, "-": operator.sub, "*": operator.mul}[op](n, int(x))
                        correct.append(n)
                    label = "Step "
                elif tag == "eligibility":
                    cut = int(re.search(r"changed from \d+ to (\d+)", problem)[1])
                    correct = list(accumulate(w if s >= cut else 0 for s, w in args[-1]))
                    label = "Row "
                elif tag == "schedule":
                    rows = problem.splitlines()[1].split(": ", 1)[1][:-1].split("; ")
                    correct = list(
                        accumulate(max(map(int, row.split(": ")[1].split(", "))) for row in rows)
                    )
                    label = re.search(r"first wrong time is at (\w+ )", answer)[1]
                else:
                    pos = re.search(r"Positions in order: ([\d, ]+)", problem)[1]
                    pool = list(args[0])
                    correct = [pool.pop(int(k) - 1) for k in pos.split(", ")]
                    label = "incorrect draw is "
                draft = re.search(r"(?:steps|zero|times|draws): ([-\d, ]+)", problem)[1]
                old = list(map(int, draft.split(", ")))
                idx = next(i for i, (x, y) in enumerate(zip(old, correct), 1) if x != y)
                self.assertIn(label + str(idx), answer)
                result = sum(correct) if tag == "tickets" else correct[-1]
                self.assertEqual(int(re.findall(r"-?\d+", answer)[-1]), result)
                self.assertNotEqual(sum(old) if tag == "tickets" else old[-1], result)

    def test_prose(self):
        text = (
            "Evaporation is the process by which a liquid becomes a gas at its surface. "
            "Fast molecules escape because they have enough energy to overcome attractive forces. "
            "As these molecules leave, the average kinetic energy of the remaining liquid decreases. "
            "This is why evaporation cools the liquid."
        )
        self.assertGreater(prose_score(text), 0)
        self.assertEqual(prose_assess("Click here. " + text), (0, ("boilerplate",)))
        self.assertEqual(prose_assess("As shown above, " + text), (0, ("missing_context",)))
        self.assertEqual(prose_score(text[:-1]), 0)


if __name__ == "__main__":
    unittest.main()
