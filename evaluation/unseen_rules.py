"""Blind paired reasoning evaluation. No files, model calls, or global RNG state.

Score ' ' + option as a continuation of the full prompt, subtracting the
score of the identical continuation of 'Answer:'. Sum over answer tokens.
Pass the two winning zero-based indices for each pair to compare().
"""

from collections import Counter, defaultdict
from itertools import combinations, permutations, product
from operator import itemgetter
from random import Random
from statistics import quantiles


_PALETTES = (
    "red blue green gold",
    "milk tea juice water",
    "wood glass steel stone",
    "rose leaf root seed",
    "rain snow wind fog",
    "book pen page ink",
    "rice salt bread corn",
    "hill field lake road",
    "spring summer fall winter",
    "silk wool cotton cloth",
)
_FOUR = range(4)
_ORD = ("first", "second", "third", "fourth")


def _pair(render, solve, edits):
    """Use mention indices until all roles have been assigned to words."""
    x, y = edits
    i, j = solve(x), solve(y)
    if i is None or j is None or i == j:
        return None
    return render(x) + "\nAnswer:", render(y) + "\nAnswer:", i, j


def _only(indices):
    hits = list(indices)
    return hits[0] if len(hits) == 1 else None


def _strip(rng):
    start = rng.choice((
        "The words on a strip, from left to right, are",
        "Start with this row, reading from the left:",
        "Lay out these words from left to right:",
    ))
    side = rng.choice(("left", "right"))
    place = rng.choice(_FOUR)
    question = rng.choice((
        f"Which word is now {_ORD[place]} from the {side}?",
        f"From the {side}, what is the {_ORD[place]} word now?",
    ))
    slide = "Shift all words one place {}, wrapping at the ends."
    moves = {
        "Reverse the first three words.": (2, 1, 0, 3),
        "Reverse the last three words.": (0, 3, 2, 1),
        slide.format("left"): (1, 2, 3, 0),
        slide.format("right"): (3, 0, 1, 2),
        "Reverse the whole row.": (3, 2, 1, 0),
    }
    for u, v in permutations(_FOUR, 2):
        perm = list(_FOUR)
        perm[u], perm[v] = perm[v], perm[u]
        moves[f"Swap the {_ORD[u]} and {_ORD[v]} words."] = perm

    steps = rng.sample(list(moves), rng.randint(2, 4))
    changed = rng.randrange(len(steps))
    u, v, w = rng.sample(_FOUR, 3)
    edits = rng.choice((
        ("Reverse the first three words.", "Reverse the last three words."),
        (slide.format("left"), slide.format("right")),
        tuple(f"Swap the {_ORD[u]} and {_ORD[z]} words." for z in (v, w)),
    ))

    def sequence(edit):
        return steps[:changed] + [edit] + steps[changed + 1:]

    def render(edit):
        return "\n".join([start + " {0}, {1}, {2}, {3}.", *sequence(edit), question])

    def solve(edit):
        row = list(_FOUR)
        for step in sequence(edit):
            row = [row[i] for i in moves[step]]
        return row[place if side == "left" else 3 - place]

    return _pair(render, solve, edits)


def _route(rng):
    # The two sets of exits are permutations, so paths that split on the
    # edited turn cannot merge again on the remaining common turns.
    def exits(avoid):
        while True:
            p = rng.sample(_FOUR, 4)
            if all(p[i] != i and p[i] != avoid[i] for i in _FOUR):
                return p

    left = exits(_FOUR)
    right = exits(left)
    start = rng.choice(_FOUR)
    turns = [rng.choice(("left", "right")) for _ in range(rng.randint(2, 4))]
    changed = rng.randrange(len(turns))
    intro, question = rng.choice((
        ("Each room has a sign and two exits.", "What does the final sign say?"),
        ("Each room has a word on its door.", "Which word is on the last room you reach?"),
        ("The word in brackets names each room.", "What is the name of your final room?"),
    ))
    exits_format = rng.choice(("left to {}, right to {}.", "left: {}; right: {}."))
    rooms = [f"Room {i+1} [{{{i}}}]: " + exits_format.format(left[i]+1, right[i]+1)
             for i in _FOUR]

    def path(edit):
        return turns[:changed] + [edit] + turns[changed+1:]

    def render(edit):
        walk = f"Start in room {start+1}. Go " + ", then ".join(path(edit)) + "."
        return "\n".join([intro, *rooms, walk, question])

    def solve(edit):
        here = start
        for turn in path(edit):
            here = (left if turn == "left" else right)[here]
        return here

    return _pair(render, solve, ("left", "right"))


def _price(rng):
    unit, other = rng.choice((("dot", "bar"), ("star", "ring"), ("tick", "square")))
    a, b = rng.sample(range(1, 5), 2)
    fixed = rng.randint(1, 3)
    counts = list(product(range(1, 6), repeat=2))

    def value(card, rate):
        return rate * card[0] + fixed * card[1]

    possible = [{value(c, r) for c in counts} for r in (a, b)]
    common = sorted(possible[0] & possible[1])
    if not common:
        return None
    goal = rng.choice(common)
    cards = [rng.choice([c for c in counts if value(c, r) == goal]) for r in (a, b)]
    near = [c for c in counts if 0 < min(abs(value(c, r) - goal) for r in (a, b)) <= 2]
    if len(near) < 2:
        return None
    cards.extend(rng.sample(near, 2))
    rng.shuffle(cards)
    intro, question = rng.choice((
        ("Add the points on each card.", f"Which card scores exactly {goal}?"),
        ("A card's score is the sum of its marks.", f"Which card totals {goal} points?"),
        ("Count all the marks at these rates.", f"Which card earns {goal} points in all?"),
    ))
    def amount(n, noun):
        return f"{n} {noun}" + ("s" if n != 1 else "")

    body = [f"{{{i}}}: {amount(x, unit)} and {amount(y, other)}."
            for i, (x, y) in enumerate(cards)]
    rates_format = rng.choice((
        f"Each {unit} scores {{}}. Each {other} scores {fixed}.",
        f"Points per {unit}: {{}}. Points per {other}: {fixed}.",
    ))

    def render(rate):
        return "\n".join([intro, rates_format.format(rate), *body, question])

    def solve(rate):
        return _only(i for i, c in enumerate(cards) if value(c, rate) == goal)

    return _pair(render, solve, (a, b))


def _matching(rng):
    # An alternating cycle has two perfect matchings. Fixing one slot
    # determines all remaining placements by elimination.
    cycle = rng.sample(range(1, 5), 4)
    fits = [rng.sample([cycle[i-1], cycle[i]], 2) for i in _FOUR]
    rng.shuffle(fits)
    given, ask = rng.sample(cycle, 2)
    intro = rng.choice((
        "Put one tile in each of slots 1 to 4. Use every tile once.",
        "Fill slots 1 to 4 with the four tiles, one per slot.",
        "Assign each tile to a different slot numbered 1 to 4.",
    ))
    listing = [f"{{{i}}} fits only slots {x} and {y}." for i, (x, y) in enumerate(fits)]
    rule = rng.choice((
        f"In slot {given}, put the {{}} tile in the list that fits there.",
        f"Of the tiles that fit slot {given}, give it to the {{}} one listed.",
    ))

    def render(edit):
        return "\n".join([intro, *listing, rule.format(edit), f"Which tile goes in slot {ask}?"])

    def solve(edit):
        candidates = [i for i in _FOUR if given in fits[i]]
        assigned = {given: candidates[0 if edit == "first" else -1]}
        while ask not in assigned:
            for i in _FOUR:
                if i not in assigned.values():
                    remaining = set(fits[i]) - assigned.keys()
                    if len(remaining) == 1:
                        assigned[remaining.pop()] = i
                        break
            else:
                return None
        return assigned[ask]

    return _pair(render, solve, ("first", "last"))


def _ring(rng):
    lids, beads = rng.choice((
        (("flat", "round"), ("black", "white")),
        (("thin", "thick"), ("dark", "light")),
        (("small", "large"), ("pink", "gray")),
    ))
    boxes = rng.sample(list(product(lids, beads)), 4)
    directions = ("next", "previous")
    original = [rng.choice(axis) for axis in (directions, lids, beads)]
    changed = rng.randrange(3)
    intro = rng.choice((
        "The boxes form a loop in the order shown. The first follows the last.",
        "Here are four boxes in circular order. After the last comes the first.",
        "Read the boxes in a circle, going back to the first after the last.",
    ))
    listing = [f"{{{i}}}: {lid} lid, {bead} bead." for i, (lid, bead) in enumerate(boxes)]
    transfer = rng.choice((
        "All boxes pass their beads to the {} box at once. Lids stay put.",
        "Move each bead once, to the {} box. Do not move the lids.",
    ))

    def settings(edit):
        return original[:changed] + [edit] + original[changed+1:]

    def render(edit):
        direction, lid, bead = settings(edit)
        rule = transfer.format(direction)
        question = f"Which box now has a {lid} lid and a {bead} bead?"
        return "\n".join([intro, *listing, rule, question])

    def solve(edit):
        direction, lid, bead = settings(edit)
        step = 1 if direction == "next" else -1
        return _only(i for i in _FOUR
                     if boxes[i][0] == lid and boxes[(i-step) % 4][1] == bead)

    return _pair(render, solve, (directions, lids, beads)[changed])


def _splice(rng):
    x, y, z = rng.choice(("ABC", "XYZ", "PQT", "LMN"))
    source = "".join(rng.choices(x + x + y + y + z, k=rng.randint(8, 12)))
    ends, chunks = ("first", "last"), (x+y, y+x)

    def cut(end, chunk):
        where = source.find(chunk) if end == "first" else source.rfind(chunk)
        if where >= 0:
            return source[:where] + source[where+2:]

    outputs = [cut(e, c) for e, c in product(ends, chunks)]
    if None in outputs or len(set(outputs)) != 4:
        return None
    rng.shuffle(outputs)
    change_end = rng.choice((True, False))
    fixed = rng.choice(chunks if change_end else ends)
    intro = rng.choice(("A cutter starts with", "The input strip reads", "Start with"))
    instruction = rng.choice((
        "Remove just the {} occurrence of {}. Close the gap.",
        "Find the {} copy of {} and delete those two letters. Join the pieces.",
    ))
    lines = [f"{{{i}}}: {s}" for i, s in enumerate(outputs)]

    def settings(edit):
        return (edit, fixed) if change_end else (fixed, edit)

    def render(edit):
        end, chunk = settings(edit)
        rule = instruction.format(end, chunk)
        return "\n".join([f"{intro} {source}.", rule, *lines, "Which card shows the result?"])

    def solve(edit):
        return outputs.index(cut(*settings(edit)))

    return _pair(render, solve, ends if change_end else chunks)


def _heats(rng):
    pivot = rng.randint(3, 7)
    values = rng.sample(range(1, 10), 4)
    distances = [abs(v - pivot) for v in values]
    criteria = [("larger", "smaller")]
    if len(set(distances)) == 4:
        criteria.append(("closer", "farther"))
    round_one, final = rng.choice(criteria), rng.choice(criteria)
    change_first = rng.choice((True, False))
    fixed = rng.choice(final if change_first else round_one)
    intro = rng.choice((
        "Each pair sends one winner to the final.",
        "The winners of the two pairs meet in the final.",
        "Pick one winner from each pair. Those two play in the final.",
    ))
    pairs = [f"Pair {i//2+1}: {{{i}}} ({values[i]}) against {{{i+1}}} ({values[i+1]})."
             for i in (0, 2)]

    def settings(edit):
        return (edit, fixed) if change_first else (fixed, edit)

    def rule(criterion):
        if criterion in ("larger", "smaller"):
            return f"the {criterion} number wins."
        size = "smaller" if criterion == "closer" else "larger"
        return f"the number with the {size} distance from {pivot} wins."

    def render(edit):
        first, last = settings(edit)
        return "\n".join([intro, *pairs, "In each pair, " + rule(first),
                          "In the final, " + rule(last), "Who wins the final?"])

    def winner(contestants, criterion):
        scores = distances if criterion in ("closer", "farther") else values
        pick = max if criterion in ("larger", "farther") else min
        return pick(contestants, key=scores.__getitem__)

    def solve(edit):
        first, last = settings(edit)
        return winner([winner((0, 1), first), winner((2, 3), first)], last)

    return _pair(render, solve, round_one if change_first else final)


def _priority(rng):
    marks = rng.sample(("star", "circle", "square", "heart", "line", "dot"), 6)
    ranks = rng.sample(range(1, 5), 4)
    rules = [(mark, rng.choice(("present", "absent"))) for mark in marks[:4]]
    rng.shuffle(rules)
    order = ("highest", "lowest")
    change_rank = rng.choice((True, False))
    fixed = rng.choice(order)
    intro = rng.choice(("A pass shows only", "The only marks on a pass are",
                        "A pass carries just these marks:"))
    listing = [f"{{{i}}} (rank {ranks[i]}): {mark} {state}."
               for i, (mark, state) in enumerate(rules)]
    question = rng.choice((
        "Among matching rules, which has the {} rank number?",
        "Which rule matches the pass and has the {} number among matches?",
    ))

    def settings(edit):
        return (marks[:2] + [marks[4]], edit) if change_rank else (marks[1:3] + [edit], fixed)

    def render(edit):
        symbols, rank = settings(edit)
        line = f"{intro} {symbols[0]}, {symbols[1]} and {symbols[2]}."
        return "\n".join([line, *listing, question.format(rank)])

    def solve(edit):
        symbols, rank = settings(edit)
        matches = [i for i, (mark, state) in enumerate(rules)
                   if (mark in symbols) == (state == "present")]
        if len(matches) < 2:
            return None
        return (max if rank == "highest" else min)(matches, key=ranks.__getitem__)

    return _pair(render, solve, order if change_rank else (marks[0], marks[3]))


_FAMILIES = (
    ("strip", _strip, 128),
    ("route", _route, 128),
    ("price", _price, 128),
    ("matching", _matching, 128),
    ("ring", _ring, 128),
    ("splice", _splice, 120),
    ("heats", _heats, 120),
    ("priority", _priority, 120),
)


def _transitions(rng, n, offsets=None):
    """Equal marginals, and each directed non-self transition within one."""
    if offsets is None:
        offsets = rng.sample((1, 2, 3), 3)
    pairs = [(i, (i + offsets[k % 3]) % 4) for k in range(n // 4) for i in _FOUR]
    rng.shuffle(pairs)
    return pairs


def _place(rng, words, positions, answers):
    """Place the two gold words, then randomize the other two positions."""
    fixed = dict(zip(positions, answers))
    rest = [word for word in words if word not in answers]
    rng.shuffle(rest)
    return [fixed[i] if i in fixed else rest.pop() for i in _FOUR]


def _problems(rng, make, n):
    remaining = Counter(_transitions(rng, n))
    seen = set()
    for _ in range(1000 * n):
        candidate = make(rng)
        if candidate is None:
            continue
        a, b, u, v = candidate
        if rng.randrange(2):
            a, b, u, v = b, a, v, u
        if not remaining[u, v] or a in seen or b in seen:
            continue
        seen.update((a, b))
        remaining[u, v] -= 1
        yield a, b, u, v
        if not any(remaining.values()):
            return
    raise RuntimeError(f"Could not balance {make.__name__}: {+remaining}")


def items(seed: int):
    """Yield 1,000 paired rows in deterministic, shuffled order."""
    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    rng = Random(seed)
    rows = []
    offsets = rng.sample((1, 2, 3), 3)
    for family, make, n in _FAMILIES:
        # Rotate the extra transitions across families (83 or 84 of each
        # ordered option-index change over the whole evaluation).
        indices = _transitions(rng, n, offsets)
        offsets = offsets[1:] + offsets[:1]
        labels = []
        block = 16 if n == 128 else 12
        for palette in rng.sample(_PALETTES, n // block):
            words = palette.split()
            for x, y in _transitions(rng, block):
                labels.append((words, (words[x], words[y])))
        rng.shuffle(labels)
        for a, b, u, v in _problems(rng, make, n):
            words, answers = labels.pop()
            mentions = _place(rng, words, (u, v), answers)
            i, j = indices.pop()
            options = _place(rng, words, (i, j), answers)
            rows.append(dict(family=family, a=a.format(*mentions), b=b.format(*mentions),
                             options=options, i=i, j=j))
    rng.shuffle(rows)
    yield from rows


_BOOTSTRAPS = 10_000
_BOOT_SEED = 13297


def _summary(results):
    n = len(results)
    a = sum(r[0] for r in results)
    b = sum(r[1] for r in results)
    both = sum(x and y for x, y, flip in results)
    flips = sum(r[2] for r in results)
    return dict(n_pairs=n, n_individual=2*n, a_correct=a, b_correct=b,
                individual_correct=a+b, individual_accuracy=(a+b)/(2*n),
                both_correct=both, both_accuracy=both/n, flips=flips, flip_rate=flips/n)


def _interval(values):
    # Inclusive percentile endpoints, linearly interpolated between draws.
    cuts = quantiles(values, n=40, method="inclusive")
    return [cuts[0], cuts[-1]]


def _contrasts(names, groups, wins):
    """Resample whole rows within family, using the same draws for every model."""
    rng = Random(_BOOT_SEED)
    n = len(wins)
    strata = [[wins[i] for i in group] for group in groups.values()]
    columns = [itemgetter(i) for i in range(len(names))]
    draws = []
    for _ in range(_BOOTSTRAPS):
        sample = [row for group in strata for row in rng.choices(group, k=len(group))]
        draws.append(tuple(sum(map(col, sample)) for col in columns))

    contrasts = []
    for i, j in combinations(range(len(names)), 2):
        left = sum(map(columns[i], wins))
        right = sum(map(columns[j], wins))
        shared = sum(w[i] and w[j] for w in wins)
        differences = [(d[i] - d[j])/n for d in draws]
        # Do not discard or smooth bootstrap samples with a zero denominator.
        lift_ci = None
        if all(d[j] for d in draws):
            lift_ci = _interval([(d[i] - d[j])/d[j] for d in draws])
        contrasts.append(dict(
            left=names[i], right=names[j], n_pairs=n,
            both_models=shared, left_only=left-shared, right_only=right-shared,
            neither=n-left-right+shared, difference=(left-right)/n,
            difference_ci95=_interval(differences),
            relative_lift=(left-right)/right if right else None,
            relative_lift_ci95=lift_ci,
        ))
    return contrasts


def _indices(pair):
    return (isinstance(pair, (list, tuple)) and len(pair) == 2
            and all(type(x) is int and x in _FOUR for x in pair))


def compare(rows, predictions):
    """Score aligned index pairs. The primary unit is an entire counterfactual.

    Differences are left minus right in both-correct proportions, not percent.
    Relative lift divides this difference by the right model's proportion.
    Intervals are paired, family-stratified pointwise 95% bootstrap intervals
    over items, not model runs. A lift with a zero denominator is null.
    """
    if not rows or not predictions:
        raise ValueError("rows and predictions must be nonempty")
    groups = defaultdict(list)
    for k, row in enumerate(rows):
        if (not isinstance(row.get("family"), str) or not row["family"]
                or not _indices((row.get("i"), row.get("j"))) or row["i"] == row["j"]):
            raise ValueError(f"Invalid family or gold indices at row {k}")
        groups[row["family"]].append(k)
    groups = dict(sorted(groups.items()))
    if not all(isinstance(name, str) and name for name in predictions):
        raise ValueError("Expected nonempty model names")
    names = sorted(predictions)
    models = {}
    success = []
    for name in names:
        guesses = predictions[name]
        if len(guesses) != len(rows):
            raise ValueError(f"{name}: expected {len(rows)} predictions, got {len(guesses)}")
        results = []
        for k, (row, guess) in enumerate(zip(rows, guesses)):
            if not _indices(guess):
                raise ValueError(f"{name}: expected two indices in 0..3 at row {k}")
            a, b = guess
            results.append((a == row["i"], b == row["j"], a != b))
        success.append([a and b for a, b, _ in results])
        models[name] = dict(overall=_summary(results), by_family={
            f: _summary([results[k] for k in group]) for f, group in groups.items()
        })
    return dict(
        primary="both_accuracy", n_pairs=len(rows), n_individual=2*len(rows),
        family_counts={f: len(group) for f, group in groups.items()},
        models=models,
        bootstrap=dict(replicates=_BOOTSTRAPS, seed=_BOOT_SEED, confidence=0.95,
                       method="paired percentile, resampling pairs within each family"),
        contrast="left minus right both_accuracy; relative_lift divides by right both_accuracy",
        pairwise=_contrasts(names, groups, list(zip(*success))) if len(names) > 1 else [],
    )
