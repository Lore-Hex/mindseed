"""Independent checks on the public prompts and report, using dummy data only."""

import json
import random
import re
import unittest
from collections import Counter, defaultdict
from itertools import permutations

from unseen_rules import compare, items


DUMMY_SEED = 1717


def _numbers(line):
    return [int(x) for x in re.findall(r"\d+", line)]


def _one(xs):
    result, = xs
    return result


def strip(lines):
    # Trace the queried position backwards to the original word.
    words = re.findall(r"[a-z]+", lines[0])[-4:]
    ordinals = ["first", "second", "third", "fourth"]
    position = _one(i for i, word in enumerate(ordinals) if word in lines[-1])
    if "right" in lines[-1]:
        position = 3 - position
    for line in reversed(lines[1:-1]):
        if line.startswith("Swap"):
            a, b = [i for i, word in enumerate(ordinals) if word in line]
            if position in (a, b):
                position = a + b - position
        elif line.startswith("Shift"):
            position = (position + (1 if "left" in line else -1)) % 4
        elif line.startswith("Reverse the whole"):
            position = 3 - position
        elif line.startswith("Reverse the first"):
            if position < 3:
                position = 2 - position
        elif line.startswith("Reverse the last"):
            if position > 0:
                position = 4 - position
        else:
            raise AssertionError(line)
    return words[position]


def route(lines):
    # Reconstruct the inverse of each directed exit map and work back from
    # every possible destination. Exactly one must lead back to the start.
    inverse = {"left": {}, "right": {}}
    rooms = {}
    for line in lines[1:5]:
        room, left, right = _numbers(line)
        if len({room, left, right}) != 3:
            raise AssertionError(line)
        rooms[room] = re.search(r"\[(\w+)\]", line)[1]
        inverse["left"][left] = room
        inverse["right"][right] = room
    start, = _numbers(lines[5])
    turns = re.findall("left|right", lines[5])

    def origin(room):
        for turn in reversed(turns):
            room = inverse[turn][room]
        return room

    return _one(name for room, name in rooms.items() if origin(room) == start)


def price(lines):
    goal, = _numbers(lines[-1])
    rates = {noun: int(rate) for noun, rate in re.findall(
        r"(?:Each |Points per )(\w+)(?: scores|:) (\d+)", lines[1])}
    totals = {}
    for line in lines[2:6]:
        name, detail = line.split(": ")
        points = []
        for count, noun in re.findall(r"(\d+) (\w+)", detail):
            points.extend([rates[noun.removesuffix("s")]] * int(count))
        totals[name] = sum(points)
    return _one(name for name, total in totals.items() if total == goal)


def matching(lines):
    names = [s.split()[0] for s in lines[1:5]]
    allowed = [_numbers(s) for s in lines[1:5]]
    given, = _numbers(lines[5])
    query, = _numbers(lines[6])
    fits = [i for i, possible in enumerate(allowed) if given in possible]
    forced = min(fits) if "first" in lines[5] else max(fits)
    valid = _one(p for p in permutations(range(1, 5))
                 if p[forced] == given and all(n in a for n, a in zip(p, allowed)))
    return names[valid.index(query)]


def ring(lines):
    names, lids, beads = [], [], []
    for line in lines[1:5]:
        name, lid, bead = re.fullmatch(r"(\w+): (\w+) lid, (\w+) bead\.", line).groups()
        names.append(name)
        lids.append(lid)
        beads.append(bead)
    if "next" in lines[5]:
        beads.insert(0, beads.pop())
    elif "previous" in lines[5]:
        beads.append(beads.pop(0))
    else:
        raise AssertionError(lines[5])
    return _one(name for name, lid, bead in zip(names, lids, beads)
                if lid in lines[6] and bead in lines[6])


def splice(lines):
    source = re.search(r"[A-Z]{3,}", lines[0])[0]
    chunk = re.search(r"\b[A-Z]{2}\b", lines[1])[0]
    positions = [i for i, pair in enumerate(zip(source, source[1:]))
                 if "".join(pair) == chunk]
    if len(positions) < 2:
        raise AssertionError(lines)
    i = min(positions) if "first" in lines[1] else max(positions)
    result = "".join(ch for k, ch in enumerate(source) if k not in (i, i+1))
    cards = dict(line.split(": ") for line in lines[2:6])
    if len(set(cards.values())) != 4:
        raise AssertionError(lines)
    return _one(name for name, code in cards.items() if code == result)


def heats(lines):
    contestants = re.findall(r"(\w+) \((\d+)\)", " ".join(lines[1:3]))

    def play(a, b, line):
        x, y = int(a[1]), int(b[1])
        if "distance" in line:
            target, = _numbers(line)
            x, y = (x-target)**2, (y-target)**2
        if x == y:
            raise AssertionError("tied match")
        return a if (x > y) == ("larger" in line) else b

    a, b, c, d = contestants
    return play(play(a, b, lines[3]), play(c, d, lines[3]), lines[4])[0]


def priority(lines):
    rules = {}
    for line in lines[1:5]:
        name, rank, mark, status = re.fullmatch(
            r"(\w+) \(rank (\d)\): (\w+) (present|absent)\.", line).groups()
        rules[int(rank)] = (name, mark, status)
    order = range(4, 0, -1) if "highest" in lines[5] else range(1, 5)
    for rank in order:
        name, mark, status = rules[rank]
        on_pass = re.search(r"\b" + mark + r"\b", lines[0])
        if status == ("present" if on_pass else "absent"):
            return name
    raise AssertionError("no rule matched")


SOLVERS = {f.__name__: f for f in (strip, route, price, matching, ring, splice, heats, priority)}


def mentions(prompt, options):
    return [w for w in re.findall("[a-z]+", prompt.lower()) if w in options]


class GenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(items(DUMMY_SEED))

    def test_local_rng_and_reproducibility(self):
        state = random.getstate()
        self.assertEqual(list(items(DUMMY_SEED)), self.rows)
        other = list(items(42))
        self.assertEqual(len(other), 1000)
        self.assertNotEqual({r["a"] for r in other}, {r["a"] for r in self.rows})
        self.assertEqual(state, random.getstate())

    def test_rendered_pairs(self):
        self.assertEqual(len(self.rows), 1000)
        seen = set()
        for k, row in enumerate(self.rows):
            with self.subTest(row=k, family=row["family"]):
                self.assertEqual(set(row), {"family", "a", "b", "options", "i", "j"})
                options = row["options"]
                self.assertIs(type(options), list)
                self.assertEqual(len(options), 4)
                self.assertEqual(len(set(options)), 4)
                for word in options:
                    self.assertRegex(word, r"^[a-z]{2,8}$")
                self.assertNotEqual(row["i"], row["j"])
                for side, answer in (("a", "i"), ("b", "j")):
                    prompt = row[side]
                    self.assertIs(type(row[answer]), int)
                    self.assertIn(row[answer], range(4))
                    self.assertLess(len(prompt), 750)
                    self.assertTrue(prompt.endswith("\nAnswer:"))
                    self.assertEqual(prompt.count("Answer:"), 1)
                    self.assertCountEqual(mentions(prompt, options), options)
                    masked = re.sub(r"\b(?:" + "|".join(options) + r")\b", "#", prompt)
                    self.assertNotIn(masked, seen)
                    seen.add(masked)
                    answer_word = SOLVERS[row["family"]](prompt.splitlines()[:-1])
                    self.assertEqual(answer_word, options[row[answer]], prompt)
                a, b = [re.findall(r"\w+|\W", row[side]) for side in ("a", "b")]
                self.assertEqual(len(a), len(b))
                edits = [(x, y) for x, y in zip(a, b) if x != y]
                self.assertEqual(len(edits), 1, row)
                for token in edits[0]:
                    self.assertTrue(token.isalnum())
                    self.assertNotIn(token.lower(), options)

    def test_balance(self):
        groups = defaultdict(list)
        for r in self.rows:
            groups[r["family"]].append(r)
        self.assertEqual(set(groups), set(SOLVERS))
        self.assertEqual(sorted(map(len, groups.values())), [120]*3 + [128]*5)
        for family, rows in groups.items():
            with self.subTest(family=family):
                for answer in ("i", "j"):
                    indices, roles, labels = Counter(), Counter(), Counter()
                    for r in rows:
                        word = r["options"][r[answer]]
                        indices[r[answer]] += 1
                        roles[mentions(r["a"], r["options"]).index(word)] += 1
                        labels[word] += 1
                    expected = {i: len(rows)//4 for i in range(4)}
                    self.assertEqual(indices, expected)
                    self.assertEqual(roles, expected)
                    for r in rows:
                        self.assertEqual(len({labels[w] for w in r["options"]}), 1)
                self.check_transitions(rows)
        self.check_transitions(self.rows)

    def check_transitions(self, rows):
        counts = Counter((r["i"], r["j"]) for r in rows)
        self.assertEqual(set(counts), set(permutations(range(4), 2)))
        self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)


class ComparisonTests(unittest.TestCase):
    def test_full_report(self):
        rows = list(items(DUMMY_SEED))
        guesses = {
            "A": [[r["i"], r["j"]] for r in rows],
            "B": [[r["i"], r["i"]] for r in rows],
            "C": [[r["j"], r["i"]] for r in rows],
        }
        result = compare(rows, guesses)
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))
        self.assertEqual(result["primary"], "both_accuracy")
        self.assertEqual(result["n_pairs"], 1000)
        self.assertEqual(result["n_individual"], 2000)
        for name, individual, both, flip in (("A", 1, 1, 1), ("B", 0.5, 0, 0), ("C", 0, 0, 1)):
            model = result["models"][name]
            self.assertEqual(set(model["by_family"]), set(SOLVERS))
            self.assertEqual(model["overall"]["both_correct"], 1000 * both)
            self.assertEqual(model["overall"]["individual_correct"], 2000 * individual)
            self.assertEqual(model["overall"]["flips"], 1000 * flip)
            for summary in [model["overall"], *model["by_family"].values()]:
                self.assertEqual(summary["both_accuracy"], both)
                self.assertEqual(summary["individual_accuracy"], individual)
                self.assertEqual(summary["flip_rate"], flip)
        contrasts = result["pairwise"]
        self.assertEqual([(p["left"], p["right"]) for p in contrasts],
                         [("A", "B"), ("A", "C"), ("B", "C")])
        for p in contrasts:
            expected = int(p["left"] == "A")
            self.assertEqual(p["difference_ci95"], [expected, expected])
            self.assertEqual(p["left_only"], 1000 * expected)
            self.assertIsNone(p["relative_lift"])
            self.assertIsNone(p["relative_lift_ci95"])

    def test_stratified_paired_bootstrap(self):
        rows = [{"family": f, "i": 0, "j": 1} for f in ["x"]*6 + ["y"]*2]
        hit, miss = [0, 1], [2, 3]
        guesses = {"A": [hit]*6 + [miss]*2, "B": [miss]*6 + [hit]*2, "C": [hit]*8}
        result = compare(rows, guesses)
        self.assertEqual(result, compare(rows, dict(reversed(list(guesses.items())))))
        ab, ac, bc = result["pairwise"]
        # Within each family the difference is constant. An unstratified
        # draw would give an interval with nonzero width.
        self.assertEqual(ab["difference"], 0.5)
        self.assertEqual(ab["difference_ci95"], [0.5, 0.5])
        self.assertEqual(ab["relative_lift"], 2)
        self.assertEqual(ab["relative_lift_ci95"], [2, 2])
        self.assertEqual(ac["difference_ci95"], [-0.25, -0.25])
        self.assertEqual(bc["difference_ci95"], [-0.75, -0.75])
        for row in rows:
            row["family"] = "same"
        guesses = {"A": [hit, miss]*4, "B": [hit, miss]*4, "C": [miss, hit]*4}
        ab, ac, bc = compare(rows, guesses)["pairwise"]
        self.assertEqual(ab["difference_ci95"], [0, 0])
        self.assertEqual(ab["both_models"], 4)
        self.assertEqual(ab["neither"], 4)
        self.assertEqual(ac["both_models"], 0)
        self.assertEqual(ac["left_only"], 4)
        self.assertEqual(ac["right_only"], 4)
        # For eight discordant pairs split 4:4, the 2.5% and 97.5%
        # quantiles of the bootstrap difference are -6/8 and 6/8.
        self.assertEqual(ac["difference_ci95"], [-0.75, 0.75])
        self.assertEqual(ac["difference_ci95"], bc["difference_ci95"])

    def test_alignment_and_invalid_indices(self):
        rows = [{"family": "test", "i": 2, "j": 3}]
        for guesses in ([], [[2, 3]]*2, [[2]], [[True, 0]], [[4, 1]], [[0, -1]], [[0, 2.0]]):
            with self.assertRaises(ValueError):
                compare(rows, {"A": guesses})
        with self.assertRaises(ValueError):
            compare([dict(rows[0], i=3)], {"A": [[0, 0]]})


if __name__ == "__main__":
    unittest.main()
