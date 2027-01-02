# SPDX-License-Identifier: Apache-2.0
"""Solve the displayed problems independently of the generation schedule."""

import re
import runpy
from collections import Counter
from pathlib import Path

module = runpy.run_path(str(Path(__file__).with_name("transfer06.py")))
SEED = 72460231353


def solve(family, text):
    """Return answer, role, and a version with the decisive premise masked."""
    if family == "shop":
        costs = {int(n): word for word, n in re.findall(r"A (\w+) costs (\d+) coins?\.", text)}
        assert len(costs) == 4
        money = int(re.search(r"has (\d+) coins", text)[1])
        best = max(n for n in costs if n <= money)
        assert money not in costs
        return costs[best], sorted(costs).index(best), re.sub(r"has \d+", "has _", text)

    if family == "boxes":
        boxes = dict(re.findall(r"Box (\d) holds a (\w+)", text))
        closed = set(re.search(r"lids on boxes (\d) and (\d)", text).groups())
        sprayed = set(re.search(r"sprays boxes (\d) and (\d)", text).groups())
        assert len(closed) == len(sprayed) == 2
        (wet,) = sprayed - closed
        return boxes[wet], int(wet) - 1, re.sub(r"lids on boxes \d and \d", "_", text)

    if family == "table":
        seats = re.search(r"sit ([^.]+)\.", text)[1].replace(" and ", ", ").split(", ")
        fruit = dict(re.findall(r"(\w+) has a (\w+)", text))
        assert len(fruit) == 4 and set(fruit) == set(seats)
        person = re.search(r"does (\w+) receive", text)[1]
        step = 1 if "one seat clockwise." in text else -1
        giver = (seats.index(person) - step) % 4
        return fruit[seats[giver]], giver, text.replace("counterclockwise", "clockwise")

    assert family == "camp"
    rooms = {color: action for action, color in re.findall(r"(\w+) in the (\w+) room", text)}
    rules = {
        weather: color
        for color, weather in re.findall(r"to the (\w+) room if it (rains|stays dry)", text)
    }
    assert len(rooms) == 4 and len(rules) == 2
    weather = re.search(r"Today it ([^.]+)", text)[1]
    room = rules[weather]
    return rooms[room], sorted(rooms).index(room), re.sub(r"Today it [^.]+", "_", text)


def check(rows, control):
    counts = Counter(pair["family"] for pair in rows)
    assert len(counts) == 4 and set(counts.values()) == {100}
    seen = set()
    for family in counts:
        stats = {}
        for row in rows:
            if row["family"] != family:
                continue
            assert set(row) == {"family", "options", "a", "b", "i", "j"}
            options = row["options"]
            assert isinstance(options, list) and len(options) == len(set(options)) == 4
            assert all(re.fullmatch("[a-z]+", word) for word in options)
            assert (row["i"] == row["j"]) == control
            masks = []
            for side, key in (("a", "i"), ("b", "j")):
                prompt = row[side]
                assert prompt not in seen
                seen.add(prompt)
                assert prompt.endswith("?\nAnswer:") and prompt.count("\n") == 1
                assert len(prompt.split()) < 100
                tokens = re.findall("[a-zA-Z]+", prompt)
                assert all(tokens.count(w) == 1 for w in options)
                index = row[key]
                assert type(index) is int and 0 <= index < 4
                answer, role, mask = solve(family, prompt)
                masks.append(mask)
                assert options[index] == answer
                mention = [w for w in tokens if w in options].index(answer)
                for axis, value in enumerate((index, answer, role, mention)):
                    stats.setdefault((side, axis), Counter())[value] += 1
            if not control:
                assert masks[0] == masks[1]
        for counter in stats.values():
            assert sorted(counter.values()) == [25] * 4
    assert len(seen) == 800
    return seen


def test_items():
    assert module["SEED"] == SEED
    rows = module["items"](SEED)
    assert rows == module["items"](SEED)
    check(rows, False)


def test_invariants():
    base = module["items"](SEED)
    controls = module["invariants"](SEED)
    seen = check(controls, True)
    assert seen.isdisjoint(row["b"] for row in base)
    for original, control in zip(base, controls, strict=True):
        assert control == {**original, "b": control["b"], "j": original["i"]}
        edits = {
            (x, y)
            for x, y in zip(
                re.findall("[A-Za-z]+", control["a"]),
                re.findall("[A-Za-z]+", control["b"]),
                strict=True,
            )
            if x != y
        }
        (change,) = edits
        before, after = change
        assert before.istitle() and after.istitle()
        assert control["a"].replace(before, after) == control["b"]
