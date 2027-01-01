# SPDX-License-Identifier: Apache-2.0
"""Offline training generators. No collection, tokenization or phase mixing.

Each constructor returns (semantic parameters, text, text). Render choices
are shared within a pair but are not part of its key. A blank line separates
the problem from its solution. Phases 0, 1 and 2 increase composition depth.
"""

import itertools
from fractions import Fraction
from math import comb, gcd
from random import Random

__all__ = ["pairs"]


def _csv(seq):
    return ", ".join(map(str, seq))


def _both(a, b):
    return tuple(sorted((a, b)))


def _stock(r, p):
    unit, pack = r.choice(
        (
            ("vials", "tray"),
            ("screws", "bag"),
            ("tiles", "box"),
            ("bulbs", "carton"),
            ("labels", "roll"),
            ("cards", "packet"),
        )
    )
    size = r.randint(6, 39)
    # Even if sampling follows no receipts, 360 - 120 - 86 - 90 > 0.
    start = r.randint(360, 950)
    starts = _both(start, start + r.randint(2, size + 5))
    ops = [("in", r.randint(3, 18), r.randint(4, 24)), ("out", r.randint(16, 86), 1)]
    if p:
        ops.append(("sample", r.randint(3, 12), 1))
    if p == 2:
        ops.extend(
            [("out", r.randint(5, 30), r.randint(2, 3)), ("in", r.randint(2, 7), r.randint(8, 23))]
        )
    r.shuffle(ops)
    question = r.choice(
        (
            f"How many full packs can be made at {size} per {pack}, and how many {unit} remain loose?",
            f"Fill as many packs as possible, {size} to a {pack}. Report the pack count and the remainder.",
        )
    )
    instructions = []
    for kind, x, y in ops:
        if kind == "in":
            instructions.append(f"Add {x} lots of {y}.")
        elif kind == "sample":
            instructions.append(f"Remove one per full group of {x} now on hand for testing.")
        else:
            instructions.append(f"Ship {x}." if y == 1 else f"Ship {y} orders of {x} each.")

    def solve(n):
        prompt = (
            f"A workshop has {n} {unit}. Apply the following changes to that stock in order. "
            + " ".join(instructions)
            + " "
            + question
        )
        log = []
        for kind, x, y in ops:
            if kind == "sample":
                k = n // x
                log.append(
                    f"There are {k} full groups of {x}, leaving {n} - {k} = {n - k} after testing."
                )
                n -= k
            else:
                sign = "+" if kind == "in" else "-"
                new = n + x * y if kind == "in" else n - x * y
                amount = str(x) if y == 1 else f"({x} * {y})"
                log.append(
                    f"{'Receipt' if sign == '+' else 'Dispatch'}: {n} {sign} {amount} = {new}."
                )
                n = new
            assert n >= 0
        q, rem = divmod(n, size)
        log.append(
            f"Since {n} = {q} * {size} + {rem}, the result is {q} full packs and {rem} loose."
        )
        return prompt + "\n\n" + " ".join(log)

    return (starts, tuple(ops), size), solve(starts[0]), solve(starts[1])


_NAMES = [
    "Mira",
    "Omar",
    "Pia",
    "Hana",
    "Rene",
    "Eve",
    "Jana",
    "Rosa",
    "Ravi",
    "Max",
    "Luis",
    "Jo",
    "Leah",
    "Ivo",
    "Ali",
    "Anya",
    "Theo",
    "Ada",
    "Neil",
    "Finn",
]


def _order(r, p):
    count = 4 + p
    names = r.sample(_NAMES, count)
    legs = p + 2
    while True:
        rows = [tuple(r.randint(14, 69) for _ in range(legs)) for _ in names]
        times = [sum(row) for row in rows]
        if len(set(times)) != count:
            continue
        i, j = r.randrange(count), r.randrange(legs)
        rank = sorted(times).index(times[i])
        alt = times.copy()
        split = r.randint(12, 76)
        alt[i] += split - rows[i][j]
        if len(set(alt)) == count and sorted(alt).index(alt[i]) != rank:
            break
    # Query any displaced place, not necessarily that of the edited runner.
    lo, hi = _both(rank, sorted(alt).index(alt[i]))
    place = r.randint(lo, hi)
    rows2 = rows.copy()
    rows2[i] = rows[i][:j] + (split,) + rows[i][j + 1 :]
    start = r.choice(
        (
            "Rank the runners by total time, fastest first. The listed seconds are separate leg times.",
            "Each row gives one runner's leg times in seconds. The lowest sum wins.",
        )
    )

    def solve(data):
        lines = [start] + [f"{n}: {_csv(row)}" for n, row in zip(names, data)]
        lines.append(f"Who takes place {place + 1}, and with what time?")
        sums = [sum(row) for row in data]
        order = sorted(range(count), key=sums.__getitem__)
        totals = "; ".join(
            f"{n}: {' + '.join(map(str, row))} = {s}" for n, row, s in zip(names, data, sums)
        )
        ranked = " < ".join(f"{sums[k]} ({names[k]})" for k in order)
        k = order[place]
        return (
            "\n".join(lines) + f"\n\nAdd across each row. {totals}.\n"
            f"From least to greatest: {ranked}.\nPlace {place + 1}: {names[k]}, {sums[k]} seconds."
        )

    fixed = tuple(sorted(rows[:i] + rows[i + 1 :]))
    return (place, fixed, _both(rows[i], rows2[i])), solve(rows), solve(rows2)


def _sieve(r, p):
    # Two witnesses differ by an exact multiple of every modulus but one.
    mods = r.sample((3, 4, 5, 7, 11, 13, 17, 19), p + 2)
    jump = 1
    for m in mods[:-1]:
        jump *= m
    period = jump * mods[-1]
    low = r.randint(1, 4800)
    high = low + r.randint((3 * period) // 4, period - 1)
    a = r.randint(low, high - jump)
    b = a + jump * r.randint(1, (high - a) // jump)
    r.shuffle(mods)
    item = r.choice(("ticket number", "batch code", "counter reading", "serial number"))
    style = r.randrange(2)

    def solve(witness):
        clues = []
        log = []
        first, stride = low, 1
        for m in mods:
            target = witness % m
            if style:
                clues.append(f"Division by {m} leaves {target}.")
            else:
                clues.append(f"remainder {target} modulo {m}")
            # Enumerate a single residue cycle, not the full search interval.
            while first % m != target:
                first += stride
            stride *= m
            n = 1 + (high - first) // stride
            log.append(f"Mod {m}: first {first}, step {stride}, count {n}.")
        assert first == witness and n == 1
        facts = " ".join(clues) if style else "; ".join(clues) + "."
        return (
            f"Find the integer {item} between {low} and {high} inclusive. Check all clues: {facts}"
            "\n\nStart at the lower bound with step 1. At each clue, advance by the old step "
            "to the first match. The moduli are coprime, so multiply the step by the new modulus.\n"
            + "\n".join(log)
            + f"\nOnly {first} survives."
        )

    return (low, high, tuple(sorted(mods)), a, b), solve(a), solve(b)


def _tiles(r, p):
    length = r.randint(7 + p, 11 + p)
    alphabet = r.sample("ABCDEFGHJKLMNPQRSTUVWXYZ", r.randint(4, length - 1))
    tokens = alphabet + r.choices(alphabet, k=length - len(alphabet))
    r.shuffle(tokens)
    initial = "".join(tokens)
    while True:
        ops = []
        previous = None
        for _ in range(3 + 2 * p):
            kind = r.choice([x for x in ("flip", "left", "swap", "deal", "back") if x != previous])
            i, j = sorted(r.sample(range(length), 2))
            if kind == "left":
                i, j = r.randrange(1, length), 0
            elif kind == "deal":
                i = j = 0
            elif kind == "back":
                j = 0
            ops.append((kind, i, j))
            previous = kind
        k = r.choice([i for i, op in enumerate(ops) if op[0] != "deal"])
        kind, i, j = ops[k]
        if kind in ("swap", "flip"):
            alt = r.choice([z for z in range(i + 1, length) if z != j] or [j])
        else:
            alt = r.choice(
                [z for z in range(int(kind == "left"), length - 1 + int(kind == "left")) if z != i]
            )
        if kind in ("swap", "flip") and alt == j:
            continue
        other = ops.copy()
        other[k] = (kind, i, alt) if kind in ("swap", "flip") else (kind, alt, j)

        def run(seq):
            s = initial
            trace = [s]
            instructions = []
            for action, u, v in seq:
                if action == "flip":
                    s = s[:u] + s[u : v + 1][::-1] + s[v + 1 :]
                    label = f"Reverse positions {u + 1} through {v + 1} inclusive"
                elif action == "swap":
                    tmp = list(s)
                    tmp[u], tmp[v] = tmp[v], tmp[u]
                    s = "".join(tmp)
                    label = f"Exchange positions {u + 1} and {v + 1}"
                elif action == "back":
                    s = s[:u] + s[u + 1 :] + s[u]
                    label = f"Move the tile at {u + 1} to the end"
                elif action == "left":
                    s = s[u:] + s[:u]
                    label = f"Rotate left by {u}"
                else:
                    s = s[::2] + s[1::2]
                    label = "Take odd positions, then even ones, in order within each group"
                if s in trace:
                    return None
                trace.append(s)
                instructions.append(label + ".")
            return instructions, trace

        one, two = run(ops), run(other)
        if one and two and one[1][-1] != two[1][-1]:
            break
    intro = r.choice(("A row of tiles reads", "The strip starts as", "The initial sequence is"))

    def render(run_data):
        rules, states = run_data
        steps = "\n".join(f"{k}. {rule}" for k, rule in enumerate(rules, 1))
        return (
            f"{intro} {initial}. Count positions from 1 at the left after each move.\n{steps}\n"
            "What is the final sequence?\n\nReading the whole row after each step:\n"
            + "\n".join(f"After {k}: {s}" for k, s in enumerate(states[1:], 1))
            + f"\nThe final sequence is {states[-1]}."
        )

    # Equal tiles matter, but a bijective relabeling does not.
    pattern = tuple(initial.index(t) for t in initial)
    return (pattern, _both(tuple(ops), tuple(other))), render(one), render(two)


def _ledger(r, p):
    reserve = r.randint(5, 34) if p else 0
    fee = r.randint(2, 9) if p == 2 else 0
    count = 4 + 2 * p
    while True:
        opening = r.randint(65, 140) + reserve
        costs = [r.randint(8, 51) for _ in range(count)]
        index = r.randrange(count)
        funds = opening - reserve
        for x in costs[:index]:
            if x + fee <= funds:
                funds -= x + fee
        if 10 <= funds - fee <= 54:
            break
    a, b = costs.copy(), costs.copy()
    a[index] = r.randint(5, funds - fee)
    b[index] = r.randint(funds - fee + 1, 65)
    head = r.choice(("A buyer starts with", "The account opens with", "The initial budget is"))
    rule = f"Add a fee of {fee} to each accepted price. " if fee else ""

    def solve(data):
        n = opening
        accepted, log = [], []
        for i, x in enumerate(data, 1):
            amount = x + fee
            left = n - amount
            debit = f"({x} + {fee})" if fee else x
            if left >= reserve:
                log.append(f"{i}: {n} - {debit} = {left} >= {reserve}; accept.")
                accepted.append(i)
                n = left
            else:
                log.append(f"{i}: {n} - {debit} = {left} < {reserve}; skip, keep {n}.")
        ids = _csv(accepted) or "none"
        return (
            f"{head} {opening} credits. Process these prices in order: {_csv(data)}. {rule}"
            f"Accept exactly when the balance after all charges would be at least {reserve}. "
            "Skipping costs nothing. Which positions (from 1) are accepted, and what remains?\n\n"
            + "\n".join(log)
            + f"\nAccepted: {ids}. Balance: {n}."
        )

    return (reserve, fee, opening, tuple(a), tuple(b)), solve(a), solve(b)


def _urn(r, p):
    colors = r.sample(
        ["red", "blue", "gold", "green", "white", "black", "pink", "gray", "orange", "violet"], 3
    )
    a, b, c = colors
    obj = r.choice(("beads", "chips", "stones", "buttons", "discs"))
    size = r.randint(3, 6 + p)
    x = r.randint(1, size - 2 if p == 2 else size - 1)
    y = r.randint(1, size - x) if p == 1 else 0
    z = size - x - y
    event = f"exactly {x} {a}"
    if p == 1:
        event += f" and exactly {y} {b}"
    if p == 2:
        event += f", given that both {b} and {c} occur"
    intro = r.choice(("A bag contains", "A jar holds", "A box contains"))

    def solve(counts):
        u, v, w = counts
        n = sum(counts)
        ways = comb(n, size)
        facts = _csv(f"{k} {s}" for k, s in zip(counts, colors))
        parts = ["Count equally likely subsets, with C(n,k) denoting a choice of k from n."]
        if p == 0:
            good = comb(u, x) * comb(v + w, z)
            parts.append(
                f"Choose {x} of the {u} {a} and {z} of the {v + w} others: "
                f"C({u},{x}) * C({v + w},{z}) = {good}."
            )
        elif p == 1:
            good = comb(u, x) * comb(v, y) * comb(w, z)
            parts.append(
                f"That leaves exactly {z} {c}. Multiply the three choice counts: "
                f"C({u},{x}) * C({v},{y}) * C({w},{z}) = {good}."
            )
        else:
            ways -= comb(u + w, size) + comb(u + v, size) - comb(u, size)
            parts.append(
                f"Exclude sets lacking {b} or {c}, adding back the all-{a} sets: "
                f"C({n},{size}) - C({u + w},{size}) - C({u + v},{size}) + C({u},{size}) = {ways}."
            )
            good = comb(u, x) * (comb(v + w, z) - comb(v, z) - comb(w, z))
            parts.append(
                f"After choosing {a}, the other {z} cannot all have one color: "
                f"C({u},{x}) * (C({v + w},{z}) - C({v},{z}) - C({w},{z})) = {good}."
            )
        if p != 2:
            parts.append(f"There are C({n},{size}) = {ways} sets in all.")
        prob = Fraction(good, ways)
        result = f"{good}/{ways}"
        if gcd(good, ways) > 1:
            result += f" = {prob}"
        return prob, (
            f"{intro} the following {obj}: {facts}. Draw {size} uniformly without replacement. "
            f"What is the probability of {event}? Give a reduced fraction.\n\n"
            + " ".join(parts)
            + f" The probability is {result}."
        )

    while True:
        first = [r.randint(size, 40) for _ in range(3)]
        second = first.copy()
        second[r.randrange(3)] = r.randint(size, 40)
        q1, t1 = solve(first)
        q2, t2 = solve(second)
        if q1 != q2:
            return (p, size, x, y, _both(tuple(first), tuple(second))), t1, t2


# The words, source names, identifiers and document positions are render data.
# The two worlds share record slots, including their citation letters.
_DOMAINS = (
    ("lot bin rack aisle", "kg"),
    ("file folder volume server", "MB"),
    ("device outlet panel circuit", "W"),
    ("batch vat line plant", "L"),
    ("order crate pallet truck", "kg"),
    ("class room wing building", "seats"),
    ("plot pipe pump tank", "L"),
    ("sample case shelf cabinet", "g"),
)
_SOURCES = [
    "Ledger",
    "Journal",
    "Register",
    "Index",
    "Bulletin",
    "Log",
    "Digest",
    "Archive",
    "Report",
    "Memo",
]


def _evidence(r, p, mode, mixed):
    kinds, unit = r.choice(_DOMAINS)
    kinds = kinds.split()
    top, backup, excluded = r.sample(_SOURCES, 3)
    depth = p + 1
    # Change either one edge (different destination) or a terminal report.
    pivot = r.randrange(depth + 1)
    branch = pivot < depth
    nums = iter(r.sample(range(10, 100), 16))

    def entity(level):
        return f"{kinds[level]} {next(nums)}"

    common = [entity(i) for i in range(pivot + 1)]
    routes = [common + [entity(i) for i in range(pivot + 1, depth + 1)] for _ in range(2)]
    use = mode in ("spare", "fits")
    check = mode in ("threshold", "fits")
    booked = r.randint(10, 245) if use else 0
    cut = r.randint(23, 380) if check else 0
    if check:
        amounts = [cut - r.randint(1, 22), cut + r.randint(0, 24)]
    else:
        amounts = sorted(r.sample(range(12, 790), 2))
    caps = [x + booked for x in amounts]
    if r.getrandbits(1):
        caps.reverse()
    # Rank 0 beats rank 1. Rank 2 cannot fill a gap.
    high = r.randrange(depth)
    records = []
    edges = [[], []]

    def add(rank, subject, field, value, alt=None):
        fact = (rank, subject, field, value)
        records.append((fact, alt or fact))
        return len(records) - 1

    for i in range(depth):
        for side in range(2 if i > pivot else 1):
            src, dst = routes[side][i : i + 2]
            rank = 0 if i == high else r.randrange(2)
            alt = (rank, src, "to", routes[1][i + 1]) if i == pivot else None
            slot = add(rank, src, "to", dst, alt)
            edges[side].append(slot)
            if i <= pivot:
                edges[1].append(slot)
            if i == high:
                add(1, src, "to", entity(i + 1))

    cap_slots, used_slots = [], []
    for side in range(2 if branch else 1):
        node = routes[side][-1]
        rank = r.randrange(2)
        if side == 1 and mixed:
            rank = 2
        alt = (
            None
            if branch
            else (2 if mixed else rank, node, "capacity", caps[0] if mixed else caps[1])
        )
        cap_slots.append(add(rank, node, "capacity", caps[side], alt))
        if use:
            used_slots.append(add(r.randrange(2), node, "used", booked))
    if not branch:
        cap_slots *= 2
        used_slots *= 2

    # An excluded near-match and unrelated licensed values are not evidence.
    noise = [r.randint(booked + 1, 950), r.randint(10, 950)]
    add(2, routes[0][-1] if branch or not mixed else entity(depth), "capacity", noise[0])
    add(r.randrange(2), entity(depth), "capacity", noise[1])
    if p:
        add(0, entity(depth - 1), "to", routes[1][-1])
    if p == 2:
        add(2, routes[0][0], "to", entity(1))
        add(1, entity(depth), "capacity", min(caps) - 1)

    order = list(range(len(records)))
    if p:
        r.shuffle(order)
    else:
        # Keep the short lookup fairly local without fixing citation positions.
        order = order[:2] + r.sample(order[2:], len(order) - 2)
        if r.getrandbits(1):
            order.reverse()
    refs = {idx: f"[{chr(65 + k)}]" for k, idx in enumerate(order)}
    policy = r.choice(
        (
            f"Use {top} first, then {backup} only for missing fields. Ignore {excluded}.",
            f"For each fact, {top} overrides {backup}. Discard all {excluded} entries.",
            f"{backup} counts unless contradicted by {top}. {excluded} never counts.",
        )
    )
    field = "unused capacity" if use else "capacity"
    ask = f"Is its {field} at least {cut} {unit}?" if check else f"What is its {field} in {unit}?"
    prompt = (
        f"{policy} Follow assignments from {common[0]} to its {kinds[depth]}. "
        f"{ask} Cite the needed records or identify the gap."
    )
    arrow = r.choice((" -> ", " maps to ", " is assigned to "))

    def render(side):
        docs = []
        for idx in order:
            rank, subject, attr, val = records[idx][side]
            source = (top, backup, excluded)[rank]
            detail = arrow + val if attr == "to" else f", {attr} {val} {unit}"
            docs.append(f"{refs[idx]} {source}: {subject}{detail}.")
        path = routes[side]
        steps = [path[0]]
        for i, slot in enumerate(edges[side]):
            steps.append(f"{refs[slot]} -> {path[i + 1]}")
        proof = " ".join(steps) + ". "
        if side == 1 and mixed:
            proof += (
                f"Undetermined. Neither {top} nor {backup} gives the capacity of "
                f"{path[-1]}. The {excluded} entry cannot establish it."
            )
        else:
            proof += f"Capacity: {caps[side]} {unit} {refs[cap_slots[side]]}."
            if use:
                proof += (
                    f" Used: {booked} {unit} {refs[used_slots[side]]}. "
                    f"Unused: {caps[side]} - {booked} = {caps[side] - booked} {unit}."
                )
            if check:
                value = caps[side] - booked
                proof += f" Yes, {value} >= {cut}." if value >= cut else f" No, {value} < {cut}."
        return prompt + "\n" + "\n".join(docs) + "\n\n" + proof

    ranks = tuple(f[0] for f, _ in records)
    actual = tuple(caps[:1] if mixed and not branch else caps)
    key = (mode, depth, pivot, mixed, actual, booked, cut, ranks, tuple(noise))
    return key, render(0), render(1)


def _words(r, n):
    """Distinct short invented terms, drawn independently of rule parameters."""
    stems = r.sample(
        [
            "bi",
            "ca",
            "de",
            "fo",
            "gu",
            "hi",
            "ja",
            "ke",
            "lu",
            "mo",
            "na",
            "pe",
            "ri",
            "so",
            "tu",
            "va",
            "wu",
            "zi",
        ],
        n,
    )
    return [stem + r.choice(("l", "k", "m", "n", "r", "s", "t", "v")) for stem in stems]


def _num(n):
    return f"({n})" if n < 0 else str(n)


def _operators(r, p):
    names = _words(r, 2)
    prefix = r.getrandbits(1)

    def call(i, x, y):
        return f"{names[i]}({x},{y})" if prefix else f"{x} {names[i]} {y}"

    while True:
        factors = r.sample(range(2, 10), 2)
        signs = r.choice(((1, -1), (-1, 1)))
        program = [0, 1] + [r.randrange(2) for _ in range(p)]
        r.shuffle(program)
        moves = [(op, r.randrange(2), r.randint(3, 42)) for op in program]
        if all(pos for op, pos, k in moves):
            continue
        starts = sorted(r.sample(range(2, 54), 2))

        def run(start, moves=moves, factors=factors, signs=signs):
            path = [start]
            for op, pos, k in moves:
                x, y = (k, path[-1]) if pos else (path[-1], k)
                path.append(factors[op] * x + signs[op] * y)
            return path

        paths = [run(n) for n in starts]
        if all(len(set(path)) == len(path) and max(map(abs, path)) <= 25000 for path in paths):
            break

    rules = [
        f"{call(i, 'a', 'b')} = {factors[i]} * a {'+' if signs[i] > 0 else '-'} b" for i in range(2)
    ]
    recipe = [call(i, k, "t") if pos else call(i, "t", k) for i, pos, k in moves]
    task = (
        "Start with an unknown integer t. Use just these local rules:\n"
        + "; ".join(rules)
        + ".\nReplace t at each step, in order: "
        + "; ".join(recipe)
        + "."
    )

    def solve(path):
        proof = []
        for (op, pos, k), out, prev in zip(reversed(moves), path[:0:-1], path[-2::-1]):
            c, s = factors[op], signs[op]
            if pos:
                inv = f"{_num(out)} - {c * k}" if s > 0 else f"{c * k} - {_num(out)}"
            else:
                inv = f"({_num(out)} {'-' if s > 0 else '+'} {k}) / {c}"
            proof.append(f"Undo {names[op]}: {inv} = {prev}.")
        return (
            task + f" The final value is {path[-1]}. What was t at the start?\n\n"
            "Each rule is one-to-one in the changing input. Work backward.\n"
            + "\n".join(proof)
            + f"\nThe starting integer was {path[0]}."
        )

    signature = tuple((factors[i], signs[i], j, k) for i, j, k in moves)
    return (signature, tuple(starts)), solve(paths[0]), solve(paths[1])


def _pulse_trace(start, code, inc, fall, jump):
    x, y = start
    path = [(x, y)]
    seen = set()
    for op in code:
        if op == 0:
            x, y = y + jump, x
        elif x < y:
            seen.add(True)
            x += inc
        else:
            seen.add(False)
            y += fall
        if (x, y) in path:
            return None
        path.append((x, y))
    return path if len(seen) == 2 and 0 in code else None


def _machine(r, p):
    ops = _words(r, 2)
    u, v = r.sample("xyzuvw", 2)
    while True:
        start = tuple(r.sample(range(2, 36), 2))
        inc, fall, jump = r.sample(range(2, 21), 3)
        a = r.choices((0, 1), weights=(1, 2), k=5 + 2 * p)
        b = a.copy()
        b[r.randrange(len(a))] ^= 1
        traces = [_pulse_trace(start, code, inc, fall, jump) for code in (a, b)]
        if all(traces) and traces[0][-1] != traces[1][-1]:
            break
    rules = [
        f"{ops[0]} replaces the pair by ({v} + {jump}, {u}), using the old values.",
        f"{ops[1]} adds {inc} to {u} if {u} < {v}; otherwise it adds {fall} to {v}.",
    ]
    r.shuffle(rules)
    sep = r.choice((" / ", " then ", ", "))

    def solve(code, trace):
        log = []
        for op, (x, y), state in zip(code, trace, trace[1:]):
            if op == 0:
                why = f"swap and raise the first by {jump}"
            elif x < y:
                why = f"{x} < {y}"
            else:
                why = f"{x} >= {y}"
            log.append(f"{ops[op]} ({why}) -> {state}")
        return (
            f"A two-cell machine starts at ({u}, {v}) = {start}. "
            + " ".join(rules)
            + "\nRun "
            + sep.join(ops[i] for i in code)
            + ". Find the final ordered pair.\n\nEvaluate each instruction on the current pair:\n"
            + "\n".join(log)
            + f"\nThe machine stops at {trace[-1]}."
        )

    return (
        (start, inc, fall, jump, _both(tuple(a), tuple(b))),
        solve(a, traces[0]),
        solve(b, traces[1]),
    )


def _rewrite(start, rules, rounds):
    path = [start]
    for _ in range(rounds):
        new = "".join(rules[ch] for ch in path[-1])
        if new in path or len(new) > 62:
            return None
        path.append(new)
    return path if set("".join(path[:-1])) == rules.keys() else None


def _grammar(r, p):
    size = 4 + p
    symbols = r.sample(
        r.choice(("ABCDEFGHJKLMNPQRSTUVWXYZ", "abcdefghjkmnpqrstuvwxyz", "123456789")), size
    )
    # Name symbols by their first occurrence in the axiom. All production
    # rules are used, and renaming a whole alphabet preserves the same key.
    while True:
        extra = r.choices(range(size), k=2 + p)
        axiom = list(range(size))
        for i in extra:
            axiom.insert(r.randint(i + 1, len(axiom)), i)
        canonical = list(dict.fromkeys(axiom))
        start = "".join(symbols[canonical.index(i)] for i in axiom)
        lens = [1, 2] + r.choices([1, 2], k=size - 2)
        r.shuffle(lens)
        rules = {}
        for s, length in zip(symbols, lens):
            rhs = "".join(r.choices(symbols, k=length))
            rules[s] = rhs if rhs != s else symbols[(symbols.index(s) + 1) % size]
        alt = rules.copy()
        target = r.choice([s for s in symbols if len(rules[s]) == 2])
        j = r.randrange(2)
        rhs = list(rules[target])
        rhs[j] = r.choice([s for s in symbols if s != rhs[j]])
        alt[target] = "".join(rhs)
        paths = [_rewrite(start, mapping, p + 2) for mapping in (rules, alt)]
        if all(paths) and paths[0][-1] != paths[1][-1]:
            break
    order = r.sample(symbols, size)
    joiner = r.choice((" -> ", " becomes ", " : "))
    title = r.choice(("strand", "word", "signal", "string"))

    def solve(mapping, path):
        table = "; ".join(s + joiner + mapping[s] for s in order)
        log = "\n".join(f"Round {i}: {word}" for i, word in enumerate(path[1:], 1))
        pieces = " | ".join(mapping[s] for s in start)
        return (
            f"A {title} begins as {start}. In each round replace every symbol simultaneously, "
            "from left to right. New symbols wait until the next round.\n"
            f"{table}.\nWhat is the {title} after {p + 2} rounds?\n\n"
            f"The first replacements, before joining, are {pieces}.\n{log}"
        )

    def key(s):
        return tuple(symbols.index(t) for t in s)

    tables = [tuple(key(m[s]) for s in symbols) for m in (rules, alt)]
    return (key(start), _both(*tables), p + 2), solve(rules, paths[0]), solve(alt, paths[1])


def _best_route(moves, tolls):
    costs = [0]
    ways = [1]
    previous = [0]
    for i, toll in enumerate(tolls, 1):
        options = [(costs[i - d] + fee, i - d) for d, fee in moves if d <= i]
        best, parent = min(options)
        costs.append(best + toll)
        ways.append(sum(ways[j] for price, j in options if price == best))
        previous.append(parent)
    if ways[-1] != 1:
        return None
    route = [len(tolls)]
    while route[-1]:
        route.append(previous[route[-1]])
    return costs, route[::-1]


def _game(r, p):
    goal = r.randint(7, 9) + 3 * p
    while True:
        strides = [1, r.randint(2, 3)]
        if p:
            strides.append(r.randint(4, 5))
        moves = [(d, r.randint(2, 5 * d)) for d in strides]
        a = [r.randrange(1, 22) for _ in range(goal)]
        first = _best_route(moves, a)
        if not first or len(first[1]) < 4:
            continue
        square = r.choice(first[1][1:-1])
        b = a.copy()
        b[square - 1] += r.randint(4, 26)
        second = _best_route(moves, b)
        if not second or square in second[1] or len(second[1]) < 4:
            continue
        used = {j - i for _, route in (first, second) for i, j in itertools.pairwise(route)}
        if len(used) == len(moves):
            break
    names = _words(r, len(moves))
    move_info = [f"{name} advances {d} for {fee}" for name, (d, fee) in zip(names, moves)]
    r.shuffle(move_info)
    money = r.choice(("points", "credits", "units", "sparks"))
    intro = (
        f"On a path from 0 to {goal}, "
        + "; ".join(move_info)
        + f". Moves can repeat. Pay the move price plus the landing toll in {money}. "
    )

    def solve(tolls, result):
        costs, route = result
        terms = " or ".join(f"cost[i-{d}] + {fee}" for d, fee in moves)
        back = " -> ".join(map(str, route))
        i = route[-1]
        candidates = _csv(costs[i - d] + fee for d, fee in moves)
        return (
            intro + f"Tolls at 1 through {goal}, in order: {_csv(tolls)}. "
            f"Find the cheapest route ending exactly at {goal} and its total cost.\n\n"
            f"Starting at cost[0] = 0, take the least available entry ({terms}), "
            "ignoring negative indices. Add the toll at i. This covers every possible last move.\n"
            f"Costs from 0 onward: {_csv(costs)}.\n"
            f"At {goal}, min({candidates}) + {tolls[-1]} = {costs[-1]}. "
            f"Tracing the minimizing predecessors gives {back}, costing {costs[-1]} {money}."
        )

    return (tuple(moves), tuple(a), tuple(b)), solve(a, first), solve(b, second)


def _law(r, p):
    # With k inputs we give k+1 affinely independent experiments. Expressing
    # the prediction in this basis must give every reading nonzero weight.
    k = 1 + p
    labels = _words(r, k + 1)
    inputs, output = labels[:-1], labels[-1]
    start = tuple(r.randint(2, 18) for _ in inputs)
    increments = [r.randint(2, 9) for _ in inputs]
    while True:
        deltas = [r.randint(1, 17) for _ in inputs]
        weights = [Fraction(t, d) for t, d in zip(deltas, increments)]
        if weights[0] != 1 and all(x != y for x, y in itertools.pairwise(weights)):
            break
    trials = [start]
    for i, dx in enumerate(increments):
        row = list(trials[-1])
        row[i] += dx
        trials.append(tuple(row))
    target = tuple(x + dx for x, dx in zip(start, deltas))
    rates = [r.choice((-1, 1)) * r.randint(2, 12) for _ in inputs]
    base = r.randint(45, 260)
    pivot = r.randrange(k + 1)
    values = [base]
    for dx, rate in zip(increments, rates):
        values.append(values[-1] + dx * rate)
    other = values.copy()
    # Perturb just one reading. Keep all slopes integral and nonzero.
    step = 1
    for i in (pivot - 1, pivot):
        if 0 <= i < k:
            step *= increments[i] // gcd(step, increments[i])
    while True:
        other[pivot] = values[pivot] + r.choice((-1, 1)) * step * r.randint(1, 5)
        if all(x != y for x, y in itertools.pairwise(other)):
            break
    order = list(range(k + 1))
    if p:
        r.shuffle(order)
    device = r.choice(("mineral", "sensor", "crystal", "fluid", "film"))
    intro = (
        f"A fictional {device} has a response called {output}. Its exact law is a constant "
        "plus a fixed multiple of each input, with no interactions. "
        f"Readings ({_csv(inputs)}) -> {output}:\n"
    )

    def row(nums):
        return "(" + _csv(nums) + ")"

    def solve(readings):
        table = "\n".join(f"{row(trials[i])} -> {readings[i]}" for i in order)
        log = []
        terms = []
        pred = readings[0]
        for i, (name, dx, dt) in enumerate(zip(inputs, increments, deltas)):
            diff = readings[i + 1] - readings[i]
            slope = diff // dx
            log.append(
                f"Only {name} changes from {row(trials[i])} to {row(trials[i + 1])}: "
                f"rate = ({_num(readings[i + 1])} - {_num(readings[i])}) / {dx} = {slope}."
            )
            terms.append(f"{_num(slope)} * {dt}")
            pred += slope * dt
        return (
            intro
            + table
            + f"\nInfer the rates and predict {output} at {row(target)}.\n\n"
            + "\n".join(log)
            + f"\nRelative to {row(start)}, add the effects: "
            + f"{readings[0]} + "
            + " + ".join(terms)
            + f" = {pred}."
        )

    key = (start, tuple(increments), tuple(deltas), _both(tuple(values), tuple(other)))
    return key, solve(values), solve(other)


_AUDIT = (
    "Find the earliest wrong step and correct the final result.",
    "Where does the draft first go wrong? Repair the calculation through the end.",
    "Identify the first incorrect line and give the corrected outcome.",
)


def _arithmetic(initial, program):
    vals = [initial]
    for op, arg in program:
        v = vals[-1]
        vals.append(v + arg if op == "+" else v - arg if op == "-" else v * arg)
    return vals


def _audit(r, p):
    n = 4 + 2 * p
    start = r.randint(30, 410)
    index = r.randrange(n)
    signs = ["+", "-", "*"] + r.choices("+-*", weights=(3, 3, 1), k=n - 3)
    r.shuffle(signs)
    wrong = [(s, r.randint(2, 7 if s == "*" else 62)) for s in signs]
    draft = _arithmetic(start, wrong)
    op, old = wrong[index]
    if op == "*" and not draft[index]:
        index = next(i for i, s in enumerate(signs) if s != "*")
        op, old = wrong[index]
    choices = sorted(r.sample([i for i in range(2, 10 if op == "*" else 72) if i != old], 2))
    ask = r.choice(_AUDIT)
    label = r.choice(("counter", "running score", "register", "balance"))

    def solve(arg):
        correct = wrong.copy()
        correct[index] = (op, arg)
        states = _arithmetic(start, correct)
        instructions = "; ".join(f"{s} {x}" for s, x in correct)
        log = "\n".join(
            f"{i}. {_num(states[i - 1])} {s} {x} = {states[i]}"
            for i, (s, x) in enumerate(correct, 1)
        )
        return (
            f"The {label} starts at {start}. Apply these operations one at a time, "
            "never grouping them by precedence:\n"
            f"{instructions}.\nDraft values after successive steps: {_csv(draft[1:])}.\n{ask}\n\n"
            f"Replaying from {start} gives:\n{log}\n"
            f"Step {index + 1} is the first mismatch: the draft has {draft[index + 1]}, "
            f"but the operation gives {states[index + 1]}. The corrected {label} is {states[-1]}."
        )

    return (start, tuple(wrong), index, tuple(choices)), solve(choices[0]), solve(choices[1])


def _eligibility(r, p):
    n = 5 + 2 * p
    old = r.randint(28, 77)
    low, high = old - r.randint(2, 12), old + r.randint(2, 12)
    # Exactly one item crosses in each direction. The error location itself
    # changes, even though the old data and all the draft lines stay fixed.
    scores = [
        r.randint(low, old - 1),
        r.randint(old, high - 1),
        r.randint(1, low - 1),
        r.randint(high, 99),
    ]
    scores.extend(r.sample([s for s in range(1, 100) if not low <= s < high], n - 4))
    r.shuffle(scores)
    weights = r.sample(range(2, 65), n)
    records = tuple(zip(scores, weights))
    table = "; ".join(f"{i}: {s}/{w}" for i, (s, w) in enumerate(records, 1))
    ask = r.choice(_AUDIT)
    noun = r.choice(("rating", "score", "quality index"))
    unit = r.choice(("points", "credits", "units"))

    def tally(cut):
        totals, total = [], 0
        for score, weight in records:
            if score >= cut:
                total += weight
            totals.append(total)
        return totals

    draft = tally(old)

    def solve(cut):
        truth = tally(cut)
        idx = next(i for i in range(n) if draft[i] != truth[i])
        s, w = records[idx]
        direction = f">= {cut}, so include" if s >= cut else f"< {cut}, so exclude"
        op = "+" if s >= cut else "-"
        return (
            f"Each row gives {noun}/{unit}. Count the {unit} only when the {noun} meets "
            f"or exceeds the minimum. The minimum changed from {old} to {cut}.\n{table}.\n"
            f"Old draft, running totals starting from zero: {_csv(draft)}.\n{ask}\n\n"
            f"Row {idx + 1} is the first affected. Its {noun} is {s} {direction} its {w} {unit}. "
            f"No other {noun} crosses the cutoff. The running totals should be {_csv(truth)}. "
            f"Adjusting the old total gives {draft[-1]} {op} {w} = {truth[-1]} {unit}."
        )

    return (old, low, high, records), solve(low), solve(high)


def _schedule(r, p):
    count = 3 + p
    lanes = 2 + int(p > 0)
    stages = [tuple(r.sample(range(6, 75), lanes)) for _ in range(count)]
    idx, col = r.randrange(count), r.randrange(lanes)
    before = stages[idx][col]
    longest_other = max(v for i, v in enumerate(stages[idx]) if i != col)
    choices = sorted(r.sample([v for v in range(longest_other + 1, 105) if v != before], 2))
    if before > longest_other and r.getrandbits(1):
        choices[0] = r.randrange(2, longest_other)
    draft, elapsed = [], 0
    for row in stages:
        elapsed += max(row)
        draft.append(elapsed)
    noun = r.choice(("stage", "wave", "round"))
    ask = r.choice(_AUDIT)

    def solve(new):
        data = stages.copy()
        data[idx] = stages[idx][:col] + (new,) + stages[idx][col + 1 :]
        table = "; ".join(f"{i}: {_csv(row)}" for i, row in enumerate(data, 1))
        clock = 0
        proof = []
        for i, row in enumerate(data, 1):
            m = max(row)
            proof.append(f"{i}: {clock} + max({_csv(row)}) = {clock + m}.")
            clock += m
        return (
            f"Start at minute 0. Within a {noun} all jobs start together. The next {noun} "
            f"starts as soon as every job in the current one finishes.\n"
            f"Job durations in minutes by {noun}: {table}.\nDraft finish times: {_csv(draft)}.\n"
            f"{ask}\n\nOnly the longest job sets the duration of each {noun}.\n"
            + "\n".join(proof)
            + f"\nThe first wrong time is at {noun} {idx + 1}: "
            f"the draft allows {max(stages[idx])} minutes there instead of {max(data[idx])}. "
            f"The work ends at minute {clock}."
        )

    return (tuple(stages), idx, col, tuple(choices)), solve(choices[0]), solve(choices[1])


def _draws(bag, positions):
    pool = list(bag)
    return [pool.pop(pos - 1) for pos in positions]


def _tickets(r, p):
    n = 4 + p
    size = n + 3 + p
    bag = tuple(r.sample(range(5, 98), size))
    index = r.randrange(n)
    wrong = [r.randint(1, size - i) for i in range(n)]
    # Swapping a draw can eventually remove the same two tickets. Keep only
    # cases with distinct payouts, not just a change in the intermediate log.
    while True:
        choices = r.sample(range(1, size - index + 1), 3)
        choices[1:] = sorted(choices[1:])
        wrong[index] = choices[0]
        alternatives = [wrong[:index] + [k] + wrong[index + 1 :] for k in choices]
        draws = [_draws(bag, seq) for seq in alternatives]
        if len({sum(d) for d in draws}) == 3:
            break
        index = r.randrange(n)
    draft = draws[0]
    ask = r.choice(_AUDIT)

    def solve(positions, actual):
        pool = list(bag)
        log = []
        for i, (pos, val) in enumerate(zip(positions, actual), 1):
            log.append(f"{i}. Position {pos} in [{_csv(pool)}] pays {val}.")
            pool.pop(pos - 1)
        return (
            f"Tickets in line carry these payouts: {_csv(bag)}. Count from 1 on the left. "
            "Remove the indicated ticket at each step, closing the gap immediately. "
            f"Positions in order: {_csv(positions)}.\nDraft draws: {_csv(draft)}. "
            f"Draft sum: {sum(draft)}. {ask}\n\n"
            + "\n".join(log)
            + f"\nThe first incorrect draw is {index + 1}: "
            f"{draft[index]} should be {actual[index]}. "
            + " + ".join(map(str, actual))
            + f" = {sum(actual)}."
        )

    return (
        (bag, tuple(wrong), index, tuple(choices[1:])),
        solve(alternatives[1], draws[1]),
        solve(alternatives[2], draws[2]),
    )


_FAMILIES = {
    "execute": (_stock, _order, _sieve, _tiles, _ledger, _urn),
    "evidence": ("read", "threshold", "spare", "fits"),
    "systems": (_operators, _machine, _grammar, _game, _law),
    "revision": (_audit, _eligibility, _schedule, _tickets),
}


def pairs(family: str, phase: int, seed: int):
    """Yield (structural key, first complete text, second complete text) forever.

    Use a distinct integer seed per worker. Each shuffled block visits each
    subtype once. Evidence blocks contain four pairs, two of which lack a
    licensed reading on exactly one side, i.e. 2/8 texts are underdetermined
    before external filtering. Keys intentionally omit phase and seed: the
    actual composition, not the stream of origin, determines identity.
    """
    if family not in _FAMILIES:
        raise ValueError("unknown family: " + str(family))
    if type(phase) is not int or phase not in (0, 1, 2):
        raise ValueError("phase must be 0, 1 or 2")
    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    # Integer seeding of Random treats n and -n identically; encode the sign.
    r = Random(2 * abs(seed) + int(seed < 0))
    block = list(_FAMILIES[family])
    while True:
        r.shuffle(block)
        mixed = r.sample(range(4), 2) if family == "evidence" else ()
        for i, task in enumerate(block):
            if family == "evidence":
                params, a, b = _evidence(r, phase, task, i in mixed)
                tag = task
            else:
                params, a, b = task(r, phase)
                tag = task.__name__[1:]
            if r.getrandbits(1):
                a, b = b, a
            yield f"{family}:{tag}:{params!r}", a, b
