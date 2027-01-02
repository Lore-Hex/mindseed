# SPDX-License-Identifier: Apache-2.0
"""Black-box checks: each reader takes just one passage, without the choices."""

import re
import unittest
from collections import Counter
from itertools import permutations

import transfer04

SEED = 162943827501


def _find(pattern, text):
    match = re.search(pattern, text)
    if not match:
        raise AssertionError(f"Missing evidence for {pattern!r} in {text!r}")
    return match


def _plan(text):
    original = _find(
        r"(?:first agreed to meet by|instead of|said to gather by|original stop outside|"
        r"told the team to gather near|had planned to take them to|start the beach cleanup at|"
        r"from|picked a spot across from|rather than beside) the (\w+)",
        text,
    )[1]
    revised = _find(
        r"(?:moved the meeting point to|free concert at|asked everyone to meet by|"
        r"passengers to wait outside|found better light near|painters are heading to|"
        r"switched the starting point to|moved its lost property table to|"
        r"new starting point is across from|now gather beside) the (\w+)",
        text,
    )[1]
    stale = re.search(
        r"missed the only note|older sheet|after \w+ set out|directions from Dad|"
        r"left the original name|followed the sign|printed just before|"
        r"deleted the second|in the morning email|absent when",
        text,
    )
    current = re.search(
        r"read the only note|newer sheet|before \w+ set out|directions from Mum|"
        r"replaced the original name|followed the volunteer|printed just after|"
        r"deleted the first|in the evening email|present when",
        text,
    )
    if bool(stale) == bool(current) or original == revised:
        raise AssertionError(text)
    return "the " + (revised if current else original)


def _belonging(text):
    contents = dict(
        re.findall(
            r"the (\w+) bag (?:held|went|contained|was for|was|for) the (\w+)",
            text,
            re.IGNORECASE,
        )
    )
    for item, color in re.findall(
        r"the (?:lost )?(\w+) (?:went )?in(?:to)? the (\w+) bag", text, re.IGNORECASE
    ):
        contents[color] = item
    if len(contents) != 2 or len(set(contents.values())) != 2:
        raise AssertionError(text)

    def other(color):
        (remaining,) = contents.keys() - {color}
        return remaining

    if "bag tore" in text:
        color = other(_find(r"the (\w+) bag tore", text)[1])
    elif "traded bags" in text:
        a, first, b, second = _find(
            r"(\w+) took the (\w+) bag and (\w+) kept the (\w+) bag", text
        ).groups()
        after_trade = {a: second, b: first}
        color = after_trade[_find(r"(\w+) opened the bag", text)[1]]
    elif "switched the contents" in text:
        left, right = contents
        contents[left], contents[right] = contents[right], contents[left]
        color = _find(r"hung the (\w+) bag", text)[1]
    elif "picked up" in text:
        where = _find(r"picked up the bag on the (\w+)", text)[1]
        color = _find(rf"the (\w+) bag on (?:a|the) {where}", text)[1]
    elif "whole box" in text:
        color = _find(r"put the (\w+) bag in a box", text)[1]
    elif "changed their mind" in text:
        color = other(_find(r"going to take the (\w+) bag", text)[1])
    elif "bus ride" in text:
        position = _find(r"The bag (on|under) the seat", text)[1]
        color = _find(rf"the (\w+) bag {position} ", text)[1]
    elif "handed over" in text:
        order = re.findall(r"handed (?:over )?the (\w+) bag", text)
        order.pop({"first": 0, "second": 1}[_find(r"returned the (\w+) bag", text)[1]])
        (color,) = order
    elif "onto the table" in text:
        color = _find(r"emptied the (\w+) bag", text)[1]
    else:
        color = other(_find(r"gave the (\w+) bag to", text)[1])
    return "the " + contents[color]


def _groups(text):
    stock = int(
        _find(
            r"(?:laid|found|Of the|picnic,|There are|has|picked) (\d+) "
            r"(?:eggs|chairs|flowers|children|fresh rolls|tickets|sheets|fresh batteries|apples|clean towels)",
            text,
        )[1]
    )
    size = int(
        _find(r"(?:takes|needs|teams of|bags of|costs|stacks of) (\d+)", text)[1]
    )
    gain = re.search(r"(\d+) more|another (\d+)", text)
    if gain:
        stock += int(gain[1] or gain[2])
    else:
        stock -= int(_find(r"(?:used |basket, |buys |keep |gave )(\d+)", text)[1])
    count = 0
    while stock >= size:
        stock -= size
        count += 1
    return ("zero", "one", "two", "three", "four")[count]


def _choose(text, rules):
    # For direct properties, fill in the requested attribute and read its owner.
    # For relations like "costs less than", label both sides of the comparison.
    for request, evidence in rules:
        if match := re.search(request, text):
            want = match[1]
            fact = _find(evidence.format(want), text)
            return fact[want] if fact.groupdict() else fact[1]
    raise AssertionError(text)


def _needs(text):
    q = text.split("?")[0].split(". ")[-1]
    text = text.lower()
    if "snack and drink" in q:
        snack = _choose(
            text,
            (
                (r"wants a (\w+) snack", r"the (\w+) are {}"),
                (
                    r"something (\w+) nuts",
                    r"the (?P<with>\w+) have nuts.*the (?P<without>\w+) are plain",
                ),
                (r"food from the (\w+)", r"the (\w+) is (?:in|on) the {}"),
                (
                    r"fruit that costs (\w+)",
                    r"the (?P<less>\w+) cost less than the (?P<more>\w+)",
                ),
                (r"something (\w+) to eat", r"the (\w+) are {}"),
            ),
        )
        drink = _choose(
            text,
            (
                (r"like a (\w+) drink", r"{} (\w+) in"),
                (r"drink that comes in a (\w+)", r"the (\w+) comes in a {}"),
                (r"carry the (\w+) carton", r"the (\w+) is in a {} carton"),
                (r"what is in the (\w+) jug", r"{} (?:jug|one) holds (\w+)"),
                (
                    r"drink (\w+) sugar",
                    r"added sugar to the (?P<with>\w+) but left the (?P<without>\w+) plain",
                ),
            ),
        )
        return snack + " and " + drink

    if "two things" in q:
        top = _choose(
            text,
            (
                (r"wants (\w+) sleeves", r"the (\w+) has {}"),
                (
                    r"a coat (\w+) a hood",
                    r"the (?P<with>\w+ coat) has a hood. the (?P<without>\w+ coat) has none",
                ),
                (r"a top with (\w+)", r"the (\w+) has {}"),
                (
                    r"would like the (\w+) one",
                    r"thick (?P<heavier>\w+ sweater) and a thin (?P<lighter>\w+ sweater).*thick one weighs more",
                ),
                (
                    r"wear the (\w+) shirt",
                    r"the (?P<newer>\w+ shirt) last week and the (?P<older>\w+ shirt) last year",
                ),
            ),
        )
        shoes = _choose(
            text,
            (
                (r"ends at the (\w+)", r"the (\w+) (?:come up to|stop at) the {}"),
                (
                    r"shoes (\w+) laces",
                    r"the (?P<with>\w+) pair has laces and the (?P<without>\w+) pair slips on without",
                ),
                (r"pair with the (\w+) soles", r"the (\w+) have {} soles"),
                (r"wear the (\w+) pair", r"the (\w+) are (?:still )?{}"),
                (r"shoes kept (\w+)", r"the (\w+ shoes) are {}"),
            ),
        )
        if "laces" in text:
            shoes += " shoes"
        return f"the {top} and the {shoes}"

    if "driver and cook" in q:
        driver = _choose(
            text,
            (
                (r"a driver for (\w+)", r"(\w+) can drive only on {}"),
                (r"needs to bring a (\w+)", r"(\w+) can bring a {}"),
                (r"way to the (\w+)", r"(\w+) knows the {} route"),
                (r"someone to drive in the (\w+)", r"(\w+) can drive only in the {}"),
                (
                    r"lives near the (\w+)",
                    r"(\w+) lives (?:across town by|next to) the {}",
                ),
            ),
        )
        cook = _choose(
            text,
            (
                (r"can make (\w+)", r"(\w+) makes only {}"),
                (r"cook must bring a (\w+)", r"(\w+) can only bring a {}"),
                (
                    r"picked the (\w+) cook",
                    r"(?P<unpaid>\w+) offered to cook for free. (?P<paid>\w+) asked for a fee",
                ),
                (
                    r"cooked (\w+) this time",
                    r"(?P<inside>\w+) works only indoors and (?P<outside>\w+) works only outdoors",
                ),
                (r"a cook for (\w+)", r"(\w+) is free only for {}"),
            ),
        )
        return driver.title() + " and " + cook.title()

    if "paper and ribbon" in q:
        paper = _choose(
            text,
            (
                (
                    r"paper (\w+) a pattern",
                    r"the (?P<with>\w+ paper) has stars.*the (?P<without>\w+ paper) is plain",
                ),
                (r"wants a (\w+) finish", r"the (\w+ paper) is {}"),
                (r"gift for a (\w+)", r"(\w+ paper) for {}"),
                (r"use the (\w+) paper", r"{} sheet of (\w+ paper)"),
                (
                    r"on the (\w+) shelf",
                    r"the (?P<upper>\w+ paper) sits on the shelf above the (?P<lower>\w+ paper)",
                ),
            ),
        )
        ribbon = _choose(
            text,
            (
                (
                    r"wants the (\w+) ribbon",
                    r"the (?P<longer>\w+ ribbon) is longer than the (?P<shorter>\w+ ribbon)",
                ),
                (r"needs a (\w+) ribbon", r"the (\w+ ribbon) is {}"),
                (
                    r"ribbon sold in (\w+)",
                    r"the (?P<rolls>\w+ ribbon) comes in a roll and the (?P<strips>\w+ ribbon) comes in short strips",
                ),
                (
                    r"ribbon that costs (\w+)",
                    r"the (?P<more>\w+ ribbon) costs twice as much as the (?P<less>\w+ ribbon)",
                ),
                (r"ribbon from the (\w+)", r"the (\w+ ribbon) is in the {}"),
            ),
        )
        return paper + " and " + ribbon
    raise AssertionError(q)


_READERS = {
    "plans": _plan,
    "belongings": _belonging,
    "groups": _groups,
    "needs": _needs,
}


class Transfer04Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = list(transfer04.items(SEED))

    def test_frozen_seed(self):
        self.assertEqual(transfer04.SEED, SEED)
        self.assertEqual(self.records, list(transfer04.items(SEED)))
        self.assertNotEqual(self.records, list(transfer04.items(0)))

    def test_no_duplicate_prompts(self):
        prompts = [
            " ".join(row[key].casefold().split())
            for row in self.records
            for key in ("a", "b")
        ]
        self.assertEqual(len(prompts), 800)
        duplicates = [p for p, n in Counter(prompts).items() if n > 1]
        self.assertEqual(duplicates, [])

    def test_shape_and_contrast(self):
        for row in self.records:
            with self.subTest(prompt=row["a"]):
                self.assertIs(type(row), dict)
                self.assertEqual(set(row), {"family", "options", "a", "b", "i", "j"})
                choices = row["options"]
                self.assertIs(type(choices), list)
                self.assertEqual(len(choices), 4)
                self.assertEqual(len({s.lower() for s in choices}), 4)
                for option in choices:
                    self.assertRegex(option, r"^[A-Za-z]+(?: [A-Za-z]+)*$")
                for pos in (row["i"], row["j"]):
                    self.assertIs(type(pos), int)
                    self.assertIn(pos, range(4))
                self.assertNotEqual(row["i"], row["j"])

                questions = []
                for prompt in (row["a"], row["b"]):
                    self.assertTrue(prompt.endswith("?\nAnswer:"))
                    passage, label = prompt.split("\n")
                    self.assertEqual(label, "Answer:")
                    self.assertEqual(passage.count("?"), 1)
                    self.assertEqual(passage, " ".join(passage.split()))
                    self.assertGreaterEqual(len(passage.split()), 40)
                    self.assertLessEqual(len(prompt.split()), 95)
                    story, question = passage.rsplit(". ", 1)
                    self.assertTrue(story)
                    self.assertRegex(question, r"^(?:What|Which|Where|How) .+\?$")
                    questions.append(question)
                    self.assertFalse(
                        all(option.lower() in passage.lower() for option in choices)
                    )
                self.assertEqual(*questions)
                words = zip(row["a"].split(), row["b"].split(), strict=True)
                changes = [(a, b) for a, b in words if a != b]
                self.assertEqual(len(changes), 1)
                a, b = changes[0]
                self.assertNotEqual(a.lower(), b.lower())
                self.assertEqual(re.sub(r"\w+", "", a), re.sub(r"\w+", "", b))
                self.assertEqual(a.rstrip(".,").isdecimal(), b.rstrip(".,").isdecimal())

    def test_balance(self):
        self.assertEqual(
            Counter(r["family"] for r in self.records), {f: 100 for f in _READERS}
        )
        for family in _READERS:
            rows = [r for r in self.records if r["family"] == family]
            for key in ("i", "j"):
                self.assertEqual(
                    Counter(r[key] for r in rows), {n: 25 for n in range(4)}
                )
            pairs = Counter((r["i"], r["j"]) for r in rows)
            for pair in permutations(range(4), 2):
                self.assertIn(pairs[pair], (8, 9))

    def _check_answers(self, records):
        for row in records:
            reader = _READERS[row["family"]]
            for key, position in (("a", "i"), ("b", "j")):
                prompt = row[key]
                with self.subTest(prompt=prompt):
                    answer = reader(prompt)
                    self.assertEqual(answer, row["options"][row[position]])

    def test_frozen_answers_from_text(self):
        self._check_answers(self.records)

    def test_other_seed_from_text(self):
        self._check_answers(transfer04.items(0))


if __name__ == "__main__":
    unittest.main()
