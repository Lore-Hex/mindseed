# SPDX-License-Identifier: Apache-2.0
"""Black-box checks on the text, not on the generator's internal answers.

Run: python3 -B test_reason_lessons.py
     python3 -B test_reason_lessons.py --benchmark 100000
"""

import os
import re
import subprocess
import sys
import unittest
from collections import Counter
from datetime import datetime, timedelta
from hashlib import blake2b
from itertools import permutations
from pathlib import Path
from time import perf_counter

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from reason_lessons import lesson

FAMILIES = {
    "deliveries",
    "experiments",
    "directions",
    "networks",
    "speech",
    "travel",
    "tickets",
    "order",
}


def fields(pattern, text):
    found = re.search(pattern, text)
    if found is None:
        raise ValueError(f"{pattern!r} did not match {text!r}")
    return found.groups()


class Lessons(unittest.TestCase):
    def check_lesson(self, seed):
        family, text = lesson(seed)
        self.assertTrue(text.isascii())
        self.assertNotRegex(text, r"[<|](/?BOS|/?EOS|/?s|endoftext)[>|]")
        self.assertTrue(95 <= len(text.split()) < 300)
        doc, *parts = text.split("\n\n")
        self.assertEqual(len(parts), 4)
        qa = []
        for part in parts:
            q, a, why = fields(
                r"^(?:Question|Q): (.+\?)\n(?:Answer|Reply|A): ([^.\n]+)\. (.+)\.$", part
            )
            self.assertGreaterEqual(len(why.split()), 4)
            qa.append((q, a, why))
        self.assertEqual(len({q for q, _, _ in qa}), 4)
        self.assertEqual(len({a for _, a, _ in qa}), 4)
        self.assertEqual(
            [q.startswith(("If ", "Suppose ")) for q, _, _ in qa], [False, False, False, True]
        )
        getattr(self, "solve_" + family)(doc, qa)
        return family

    def test_printed_answers(self):
        counts = Counter()
        for seed in range(int(os.getenv("LESSON_CHECKS", "5000"))):
            with self.subTest(seed=seed):
                counts[self.check_lesson(seed)] += 1
        self.assertEqual(set(counts), FAMILIES)

    def test_boundaries(self):
        for seed in (-1, 2**29 - 1, 2**31, 2**32 - 1, 2**32, 2**64 + 7):
            with self.subTest(seed=seed):
                self.check_lesson(seed)

    def solve_deliveries(self, doc, qa):
        loads = dict(re.findall(r"(\w+) (?:took|loaded|is carrying) the (\w+)", doc))
        stops = dict(re.findall(r"(\w+) (?:goes to|heads to|serves) the (\w+)", doc))
        self.assertEqual(loads.keys(), stops.keys())
        carrier = {item: p for p, item in loads.items()}
        driver = {stop: p for p, stop in stops.items()}
        self.assertEqual((len(carrier), len(driver)), (4, 4))
        for q, a, why in qa:
            if q.startswith(("If ", "Suppose ")):
                if q.startswith("If "):
                    item, old, person = fields(r"the (\w+) moves from (\w+)'s van to (\w+)'s", q)
                else:
                    old, item, person = fields(r"Suppose (\w+) hands the (\w+) to (\w+)", q)
                self.assertEqual(carrier[item], old)
                self.assertNotEqual(stops[old], stops[person])
                expected = "The " + stops[person]
            elif q.startswith("Who"):
                person = driver[q[:-1].split()[-1]]
                if "taking" in q:
                    self.assertIn("the " + loads[person] + " to", q)
                self.assertIn(loads[person], why)
                expected = person
            elif q.startswith(("Which item", "What ")):
                person = driver[q[:-1].split()[-1]]
                expected = "The " + loads[person]
            else:
                (item,) = fields(r"the (\w+)", q)
                person = carrier[item]
                expected = "The " + stops[person]
            self.assertEqual(a, expected)
            self.assertIn(person, why)

    def solve_experiments(self, doc, qa):
        rows = re.findall(r"Trial (\w): (.+?), (.+?), (\d+) (\w+)\.", doc)
        levels = {t: {x, y} for t, x, y, _, _ in rows}
        scores = {t: int(n) for t, _, _, n, _ in rows}
        self.assertEqual(len(set(scores.values())), 4)
        (unit,) = {u for *_, u in rows}
        factors = {
            "water temperature": "water",
            "stirring speed": "stirring",
            "track surface": "track",
            "ramp height": "ramp",
            "air movement": "air",
            "cloth material": "cotton|linen",
            "soil type": "soil",
            "light level": "light",
            "floor material": "floor",
            "ball type": "ball",
            "cup material": "cup",
            "ice shape": "ice",
        }
        for q, a, why in qa:
            if "largest" in q or "smallest" in q:
                extreme = max if "largest" in q else min
                revised = scores.copy()
                if q.startswith("If "):
                    t, val = fields(r"for (\w) were corrected to (\d+)", q)
                    self.assertEqual(scores[t], extreme(scores.values()))
                    revised[t] = int(val)
                value = extreme(revised.values())
                (winner,) = [t for t, n in revised.items() if n == value]
                self.assertEqual(a, "Trial " + winner)
                self.assertIn(str(value) + " " + unit, why)
            elif "differ" in q or "apart" in q:
                (fixed,) = fields(r"[Ww]ith (.*?)[?,]", q)
                x, y = [scores[t] for t in levels if fixed in levels[t]]
                gap = abs(x - y)
                self.assertEqual(a, f"{gap} {unit if gap != 1 else unit[:-1]}")
                self.assertIn(f"{max(x, y)} minus {min(x, y)} is {gap}", why)
            else:
                (base,) = fields(r"with ([A-Z])\b", q)
                (factor,) = [keyword for name, keyword in factors.items() if name in q]
                options = []
                for t, level in levels.items():
                    diff = levels[base] ^ level
                    if len(diff) == 2 and all(re.search(factor, s) for s in diff):
                        options.append(t)
                (match,) = options
                self.assertEqual(a, "Trial " + match)
                for name in levels[base] | levels[match]:
                    self.assertIn(name, why)

    def solve_directions(self, doc, qa):
        intro, *steps = doc.split(". ")
        origin = re.findall(r"the (\w+)", intro)[-1]
        vectors = {"west": (-1, 0), "east": (1, 0), "south": (0, -1), "north": (0, 1)}
        points = {origin: (0, 0)}
        mileage = {origin: 0}
        x = y = total = 0
        for step in steps:
            end = step.rstrip(".").split()[-1]
            n, unit = fields(r"(\d+) (miles|blocks|kilometers)", step)
            (heading,) = fields(r"\b(west|east|north|south)\b", step)
            dx, dy = vectors[heading]
            x += int(n) * dx
            y += int(n) * dy
            total += int(n)
            points[end] = (x, y)
            mileage[end] = total
        self.assertEqual(len(set(points.values())), 5)
        for q, a, why in qa:
            p, s = re.findall(r"the (\w+)", q)[-2:]
            if q.startswith("How far"):
                length = abs(mileage[s] - mileage[p])
                self.assertEqual(a, f"{length} {unit}")
                self.assertEqual(sum(map(int, re.findall(r"\d+", why.split("=")[0]))), length)
                continue
            px, py = points[p]
            if q.startswith("Suppose"):
                new, old = fields(r"went (\w+) instead of (\w+)", q)
                self.assertEqual((p, old), (end, heading))
                nx, ny = vectors[new]
                px += int(n) * (nx - dx)
                py += int(n) * (ny - dy)
            sx, sy = points[s]
            self.assertNotEqual(px, sx)
            self.assertNotEqual(py, sy)
            vertical = "North" if py > sy else "South"
            horizontal = "east" if px > sx else "west"
            self.assertEqual(a, vertical + horizontal)
            self.assertIn(vertical.lower(), why)
            self.assertIn(horizontal, why)

    def solve_networks(self, doc, qa):
        lines = re.findall(r"The (\w+) line serves the (\w+) and the (\w+)\. It is (on|off)", doc)
        supply = {p: color for color, x, y, _ in lines for p in (x, y)}
        enabled = {color for color, _, _, state in lines if state == "on"}
        local = set(fields(r"The (\w+) and the (\w+) have their local", doc))
        off = set(fields(r"The (\w+) and the (\w+) have theirs off", doc))
        self.assertEqual(local | off, set(supply))
        self.assertEqual(len(supply), 4)
        for q, a, _ in qa:
            if q.startswith("If"):
                if "just the" in q:
                    (line,) = fields(r"just the (\w+) line", q)
                    self.assertNotIn(line, enabled)
                    enabled.add(line)
                else:
                    (site,) = fields(r"at the (\w+),", q)
                    self.assertIn(site, off)
                    local.add(site)
            missing = 2 if q.startswith("Which site") else int(q.startswith("Which two"))
            expected = {
                p
                for p, color in supply.items()
                if (p not in local) + (color not in enabled) == missing
            }
            self.assertEqual(set(re.findall(r"[Tt]he (\w+)", a)), expected)

    def solve_speech(self, doc, qa):
        today, speaker, listener = fields(r"On (\w+), (\w+) .*? to (\w+)[,:]", doc)
        quote = doc.split('"')[1]
        mine, yours = fields(r"my (\w+)", quote)[0], fields(r"your (\w+)", quote)[0]
        owners = {mine: speaker, yours: listener}
        returns = {speaker: yours, listener: mine}
        days = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
        shift = -1 if "yesterday" in quote else 1
        if "the day " in quote:
            shift *= 2
        for q, a, why in qa:
            if q.startswith("What "):
                (person,) = fields(r"What (?:did|will) (\w+) bring", q)
                self.assertEqual(a, "The " + returns[person])
                self.assertIn(person, why)
            elif q.startswith("Who"):
                (item,) = fields(r"(?:Whose|owns the) (\w+)", q)
                self.assertEqual(a, owners[item])
                self.assertIn(item, why)
            else:
                ref = fields(r"said on (\w+)", q)[0] if q.startswith("If") else today
                self.assertIn(ref, why)
                self.assertEqual(days[(days.index(a) - shift) % 7], ref)

    def solve_travel(self, doc, qa):
        def read(time):
            return datetime.strptime(time, "%H:%M")

        (start,) = fields(r"(\d\d:\d\d)", doc)
        (walk,) = fields(r"(\d+)[ -]minute", doc)
        services = re.findall(r"(\w+): leaves at (\d\d:\d\d), rides for (\d+)", doc)
        depart = {line: read(clock) for line, clock, _ in services}
        ride = {line: timedelta(minutes=int(n)) for line, _, n in services}
        self.assertEqual(len(depart), 4)
        for q, a, why in qa:
            if q.startswith("When"):
                (line,) = fields(r"does the (\w+)", q)
                self.assertEqual(read(a), depart[line] + ride[line])
            elif "shortest" in q or "least" in q:
                self.assertTrue(all(ride[a] < ride[line] for line in ride if line != a))
            else:
                t = fields(r"at (\d\d:\d\d)", q)[0] if q.startswith("If") else start
                ready = read(t) + timedelta(minutes=int(walk))
                self.assertEqual(depart[a], min(x for x in depart.values() if x >= ready))
                self.assertIn(ready.strftime("%H:%M"), why)
                self.assertIn(depart[a].strftime("%H:%M"), why)

    def solve_tickets(self, doc, qa):
        low, young = map(int, fields(r"under (\d+) pays \$(\d+)", doc))
        high, old = map(int, fields(r"aged (\d+) or older pays \$(\d+)", doc))
        standard = int(fields(r"else pays \$(\d+)", doc)[0])
        table = [young] * low + [standard] * (high - low) + [old] * 100
        fares = {p: table[int(age)] for p, age in re.findall(r"(\w+) is (\d+)", doc)}
        self.assertEqual(len(fares), 4)
        for q, a, why in qa:
            if q.startswith("Who"):
                (cheapest,) = [p for p in fares if fares[p] == min(fares.values())]
                self.assertEqual(a, cheapest)
            elif q.startswith("If"):
                who, age = fields(r"If (\w+) were (\d+)", q)
                self.assertEqual(a, f"${table[int(age)]}")
                self.assertNotEqual(table[int(age)], fares[who])
            elif "whole group" in q or "together" in q:
                self.assertEqual(a, f"${sum(fares.values())}")
                (repeated,) = [
                    price for price, count in Counter(fares.values()).items() if count == 2
                ]
                self.assertIn(f"Two tickets at ${repeated}", why)
            else:
                (who,) = fields(r"(?:for|does) (\w+)", q)
                self.assertEqual(a, f"${fares[who]}")

    def solve_order(self, doc, qa):
        # Enumerate every possible queue and require exactly one solution.
        before = re.findall(r"(\w+) is (?:ahead of|closer to the front than) (\w+)", doc)
        after = re.findall(r"(\w+) (?:stands behind|is farther back than) (\w+)", doc)
        before.extend((y, x) for x, y in after)
        names = sorted({p for pair in before for p in pair})
        self.assertEqual(len(names), 5)
        (order,) = [
            seq
            for seq in permutations(names)
            if all(seq.index(x) < seq.index(y) for x, y in before)
        ]
        ranks = ["first", "second", "third", "fourth", "fifth"]
        for q, a, why in qa:
            if "between" in q:
                x, y = fields(r"between (\w+) and (\w+)", q)
                lo, hi = sorted((order.index(x), order.index(y)))
                inner = order[lo + 1 : hi]
                self.assertEqual(a, ("None", "One", "Two", "Three")[len(inner)])
                self.assertIn(", ".join(inner), why)
            elif "immediately" in q:
                other = q[:-1].split()[-1]
                self.assertEqual(order.index(a) - order.index(other), 1 if "behind" in q else -1)
            else:
                if q.startswith("If"):
                    (removed,) = fields(r"If (\w+) leaves", q)
                    order = tuple(x for x in order if x != removed)
                    self.assertEqual(len(order), 4)
                else:
                    self.assertIn(", ".join(order), why)
                (rank,) = fields(r"(second|third|fourth)", q)
                self.assertEqual(a, order[ranks.index(rank)])

    def test_style_balance_and_unique_documents(self):
        seen = set()
        families = Counter()
        styles = Counter()
        in_range = 0
        for i in range(12000):
            family, text = lesson(i)
            doc, first, *_ = text.split("\n\n")
            self.assertNotIn(doc, seen)
            seen.add(doc)
            families[family] += 1
            styles[first.split(":")[0], first.split("\n")[1].split(":")[0]] += 1
            in_range += 115 <= len(text.split()) <= 215
        self.assertEqual(set(families), FAMILIES)
        self.assertTrue(all(1250 < count < 1750 for count in families.values()))
        self.assertGreater(styles["Question", "Answer"], len(seen) // 2)
        self.assertGreater(in_range, len(seen) * 0.85)

    def test_cross_process(self):
        script = (
            "from reason_lessons import lesson\nfor seed in range(256): print(repr(lesson(seed)))"
        )
        expected = "".join(repr(lesson(seed)) + "\n" for seed in range(256)).encode("ascii")
        for salt in ("1", "918"):
            actual = subprocess.check_output(
                [sys.executable, "-B", "-S", "-c", script],
                cwd=SCRIPTS,
                env=dict(os.environ, PYTHONHASHSEED=salt),
            )
            self.assertEqual(actual, expected)


def benchmark(n):
    """Time generation separately from length and duplicate checks."""
    start = perf_counter()
    for i in range(n):
        lesson(i)
    elapsed = perf_counter() - start
    print(f"{n:,} lessons in {elapsed:.3f}s: {n / elapsed:,.0f} lessons/s")
    seen = set()
    sizes = Counter()
    counts = Counter()
    for i in range(n):
        f, text = lesson(i)
        counts[f] += 1
        doc = text.partition("\n\n")[0]
        fingerprint = blake2b(doc.encode("ascii"), digest_size=16).digest()
        if fingerprint in seen:
            raise ValueError(f"repeated document digest at seed {i}")
        seen.add(fingerprint)
        sizes[len(text.split())] += 1
    words = sum(k * v for k, v in sizes.items())
    typical = sum(v for k, v in sizes.items() if 115 <= k <= 215)
    print(f"{len(seen):,} unique documents, {words:,} whitespace-delimited words")
    print(
        f"Word counts: {min(sizes)} to {max(sizes)}, mean {words / n:.1f}, "
        f"{typical / n:.1%} within 115-215"
    )
    print(dict(sorted(counts.items())))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--benchmark"]:
        benchmark(int(sys.argv[2]) if len(sys.argv) > 2 else 100000)
    else:
        unittest.main()
