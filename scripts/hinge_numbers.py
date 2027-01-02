# SPDX-License-Identifier: Apache-2.0
"""Small quantitative decisions, each revisited after a single correction."""

import random
from collections.abc import Callable, Iterable

_NAMES = [
    "Jo",
    "Lina",
    "Max",
    "Imani",
    "Omar",
    "Carmen",
    "Vic",
    "June",
    "Nico",
    "Sam",
    "Tessa",
    "Noor",
    "Pearl",
    "Ravi",
    "Alice",
    "Hugo",
    "Gwen",
    "Emiko",
    "Dani",
    "Sasha",
    "Iris",
    "Ben",
    "Felix",
    "Asha",
    "Mae",
    "Luis",
    "Alma",
    "Kit",
    "Marta",
    "Olivia",
    "Eric",
    "Wes",
    "Rosa",
    "Theo",
    "Nia",
    "Morgan",
    "Leo",
    "Grace",
]

_PLACES = [
    "Willow Creek",
    "Pine Hill",
    "Hawthorn",
    "East Lake",
    "Mill Lane",
    "Greenbank",
    "Oak Park",
    "Lakeview",
    "North Shore",
    "West End",
    "Chestnut Hill",
    "Maple Grove",
    "Cedar Point",
    "Redwood",
    "Fairview",
    "Silver Bay",
    "South Gate",
    "Riverbend",
    "Hilltop",
    "Brookside",
]


def _edit(
    rng: random.Random,
    old: int,
    options: Iterable[int],
    solve: Callable[[int], int | str],
    flip: bool,
) -> int:
    before = solve(old)
    return rng.choice([n for n in options if n != old and (solve(n) != before) == flip])


def _story(rng, family, lead, facts, question, first, change, again, second):
    rng.shuffle(facts)
    a, why = first
    b, now = second
    text = " ".join([lead, *facts, question, a + ".", why])
    text += "\n\n" + " ".join([change, again, b + ".", now])
    return family, text, a, b


def _orders(r, flip):
    pick = r.choice
    who, site = pick(_NAMES), pick(_PLACES)
    event, group, item, pack = pick(
        [
            ("print fair", "artist", "display clips", "boxes"),
            ("pottery class", "student", "clay tiles", "cartons"),
            ("garden festival", "stall", "plant labels", "packs"),
            ("chess tournament", "table", "score sheets", "pads"),
            ("quilting workshop", "quilter", "fabric squares", "bundles"),
            ("book drive", "volunteer", "address labels", "sheets"),
            ("art camp", "camper", "pastel sticks", "boxes"),
            ("photo show", "exhibitor", "mounting corners", "packets"),
            ("music weekend", "band", "guest passes", "envelopes"),
            ("school bazaar", "booth", "price tags", "bags"),
        ]
    )
    count, each = r.randint(14, 38), r.randint(4, 12)
    total = count * each
    size = pick([x for x in (6, 8, 10, 12, 15, 16, 20, 24) if 6 * x < total])
    stock = r.randint(5, total // 2)

    def solve(s):
        return (total - s + size - 1) // size

    new = _edit(r, stock, range(max(0, stock - size), stock + size + 1), solve, flip)

    def work(s):
        gap, n = total - s, solve(s)
        assert s + (n - 1) * size < count * each <= s + n * size
        need = pick(
            [
                f"At {each} per {group}, the full list calls for {count} times {each}, or {total} {item}.",
                f"Filling all {count} allocations takes {total} {item} in all ({count} times {each}).",
                f"Multiply {count} by the allowance of {each} to get a target of {total} {item}.",
            ]
        )
        left = pick(
            [
                f"Using the {s} on hand leaves {gap} for the supplier to cover.",
                f"The cupboard contributes {s}, so {total} minus {s} leaves a shortage of {gap}.",
                f"Only {gap} must come from the shop because {s} are already available.",
            ]
        )
        proof = pick(
            [
                f"With {size} in each, {n - 1} {pack} supply only {(n - 1) * size}, but {n} supply {n * size}.",
                f"The first multiple of {size} to reach {gap} is {n * size}, which takes {n} {pack}.",
                f"Dividing the shortage of {gap} by {size} and rounding up to whole {pack} gives {n}.",
            ]
        )
        return f"{n} {pack}", f"{need} {left} {proof}"

    return _story(
        r,
        "whole_orders",
        pick(
            [
                f"{who} is checking the supply order for the {site} {event} before sending it to the shop.",
                f"One last purchase for the {site} {event} falls to {who}: stocking up on {item}.",
                f"While preparing for the {event} in {site}, {who} draws up a list of {item} to buy.",
            ]
        ),
        [
            pick(
                [
                    f"The list covers {count} {group}s, and each {group} is promised exactly {each} {item}.",
                    f"Each {group} needs {each} {item}, with {count} {group}s on the final register.",
                    f"There are {count} {group}s to serve at a rate of {each} {item} apiece.",
                ]
            ),
            pick(
                [
                    f"The shop sells {item} only in sealed {pack} of {size}, with no loose extras available.",
                    f"All orders for {item} must be in full {pack}, each holding {size}.",
                ]
            ),
            pick(
                [
                    f"A cupboard count shows {stock} usable {item} left over from an earlier event.",
                    f"According to {who}'s notes, the organizers already have {stock} {item} in the cupboard.",
                ]
            ),
        ],
        pick(
            [
                f"Using that stock first, how many {pack} should {who} buy to cover every {group} with the least surplus?",
                f"What is the smallest order in {pack} that lets {who} meet every {group}'s needs including existing stock?",
            ]
        ),
        work(stock),
        pick(
            [
                f"On a second count, {who} finds that the cupboard actually holds {new} usable {item} rather than {stock}.",
                f"The stock entry of {stock} was a copying error. The correct starting inventory is {new} {item}.",
                f"Before placing the order, {who} corrects just the count of available {item} from {stock} to {new}.",
            ]
        ),
        pick(
            [
                f"How many {pack} does {who} need to order now?",
                f"What minimum order of {pack} will cover the revised shortage?",
            ]
        ),
        work(new),
    )


def generate(rng: random.Random, index: int, flip: bool) -> tuple[str, str, str, str]:
    """Use only the caller's random stream; the record number carries no signal."""
    family = rng.choice((_orders, _slots, _kits, _fees, _scores, _quotes))
    record = family(rng, flip)
    _, text, before, after = record
    assert (before != after) == flip
    assert before in text and after in text
    return record


def _scores(r, flip):
    pick = r.choice
    who, site = pick(_NAMES), pick(_PLACES)
    event = pick(
        [
            "ring toss",
            "puzzle race",
            "spelling contest",
            "beanbag toss",
            "memory game",
            "trivia contest",
            "cup stacking contest",
            "word game",
            "paper plane contest",
            "dance challenge",
            "maze challenge",
            "quiz",
        ]
    )
    bonus = r.randint(2, 12)
    low, high = sorted(r.sample(range(22, 92), 2))
    rounds = ["first", "second", "third"]
    changed = r.randrange(3)
    values = [low, high]
    r.shuffle(values)
    choices = range(10, 101)
    # At 100 an even pair sum has no in-range rounding partner above it.
    old = pick(choices[:-1])
    values.insert(changed, old)

    def solve(n):
        return (high + max(low, n)) // 2 + bonus

    new = _edit(r, old, choices, solve, flip)

    def work(n):
        scores = values.copy()
        scores[changed] = n
        result = solve(n)
        pair_sum = sum(scores) - min(scores)
        assert 2 * (result - bonus) <= pair_sum < 2 * (result - bonus + 1)
        small, middle, big = sorted(scores)
        keep = pick(
            [
                f"Drop one score of {small}. That leaves {middle} and {big}, worth {pair_sum} together.",
                f"The two highest marks, {big} and {middle}, add up to {pair_sum}. The unused mark is {small}.",
                f"Leaving out {small} gives {who} a combined score of {pair_sum} from {middle} plus {big}.",
            ]
        )
        avg = pair_sum // 2
        if pair_sum % 2:
            half = pick(
                [
                    f"Half of {pair_sum} is {avg}.5, which rounds down to {avg}.",
                    f"The mean comes to {avg}.5, so only {avg} whole points count.",
                ]
            )
        else:
            half = pick(
                [
                    f"Dividing {pair_sum} by two gives exactly {avg}.",
                    f"The average is already a whole number, {avg}.",
                ]
            )
        finish = pick(
            [
                f"Adding {bonus} bonus points brings {who} to {result}.",
                f"With the bonus, {avg} plus {bonus} makes {result} points.",
            ]
        )
        return f"{result} points", f"{keep} {half} {finish}"

    a, b, c = values
    which = rounds[changed]
    return _story(
        r,
        "best_rounds",
        pick(
            [
                f"{who} is adding up the results of the {event} at the {site} fair.",
                f"The judges at the {site} {event} are ready to post the final score for {who}.",
                f"At a weekend {event} in {site}, {who} has just finished three rounds.",
            ]
        ),
        [
            pick(
                [
                    f"The scorecard shows {a} in the first round, {b} in the second and {c} in the third.",
                    f"{who} scored {a} points to start, followed by {b} points and then {c} points.",
                    f"Reading back from the last round, the clerk reports {c} for the third, {b} for the second and {a} for the first.",
                ]
            ),
            pick(
                [
                f"For this {event}, the judges average {who}'s two highest scores. Under {site} rules, any fraction is dropped from {who}'s average.",
                    f"Only the best two marks count at {site}. Average them, then round down for {who}'s base score.",
                ]
            ),
            pick(
                [
                    f"Completing a separate challenge earns {who} an extra {bonus} points after rounding.",
                    f"Once the rounded average is known, {who} gets a single bonus of {bonus} points for teamwork.",
                ]
            ),
        ],
        pick(
            [
                f"How many points should appear beside {who}'s name on the final board?",
                f"What total should the judges give {who} for the {event}, including the bonus?",
            ]
        ),
        work(old),
        pick(
            [
                f"The clerk spots one mistake on {who}'s card. The {which} round should read {new} points instead of {old}.",
                f"A review of the {event} changes only {who}'s {which} mark, from {old} to {new} points.",
                f"The judge for the {which} round sends a corrected score of {new}, replacing {old} on the sheet.",
            ]
        ),
        pick(
            [
                f"What final score should {who} get now?",
                f"How many points should {who}'s corrected card show?",
            ]
        ),
        work(new),
    )


def _quotes(r, flip):
    pick = r.choice
    who, site = pick(_NAMES), pick(_PLACES)
    event, item = pick(
        [
            ("outdoor concert", "folding chairs"),
            ("book fair", "display stands"),
            ("sports day", "team shirts"),
            ("school play", "printed posters"),
            ("design class", "sketchbooks"),
            ("community picnic", "lunch bags"),
            ("fundraiser", "canvas totes"),
            ("winter market", "table covers"),
            ("park cleanup", "pairs of gloves"),
            ("art show", "picture frames"),
            ("dance recital", "costume belts"),
            ("science fair", "project boards"),
        ]
    )
    a, b = r.sample(
        [
            "Clover",
            "Finch",
            "Harbor",
            "Summit",
            "Maple",
            "Acorn",
            "Birch",
            "Elm",
            "Aurora",
            "Orbit",
            "Beacon",
            "Indigo",
            "Vista",
            "Flint",
            "Delta",
            "Fern",
            "Moss",
        ],
        2,
    )
    rate = r.randint(2, 14)
    diff = r.randint(1, 4)
    fee = r.randint(3, 18)
    cross = r.randint(12, 34)
    larger = fee + diff * cross + r.randrange(diff)
    options = [n for n in range(cross - 9, cross + 10) if n * diff != larger - fee]
    old = pick(options)

    def solve(n):
        return a if larger + rate * n < fee + (rate + diff) * n else b

    new = _edit(r, old, options, solve, flip)

    def work(n):
        winner = solve(n)
        margin = diff * n - (larger - fee)
        assert margin and (winner == a) == (margin > 0)
        bills = []
        for shop, price, ship in [(a, rate, larger), (b, rate + diff, fee)]:
            goods = n * price
            bills.append(
                pick(
                    [
                        f"At {shop}, {n} times ${price} is ${goods}, and delivery adds ${ship} for a total of ${goods + ship}.",
                        f"{shop} charges ${goods} for {n} {item} at ${price} each, or ${goods + ship} including the ${ship} fee.",
                        f"The {shop} bill comes to ${goods + ship}: ${ship} for delivery plus {n} lots of ${price}.",
                    ]
                )
            )
        r.shuffle(bills)
        other = b if winner == a else a
        why = pick(
            [
                f"That puts {winner} ${abs(margin)} below {other}.",
                f"Choosing {winner} saves {who} ${abs(margin)} on this order.",
            ]
        )
        return winner, " ".join([*bills, why])

    def quote(shop, price, ship):
        return pick(
            [
                f"{shop} quotes ${price} apiece and a flat delivery charge of ${ship}.",
                f"Delivery from {shop} costs ${ship} per order, with each unit priced at ${price}.",
                f"The offer from {shop} lists ${ship} for the shipment and ${price} for each unit.",
            ]
        )

    return _story(
        r,
        "delivered_cost",
        pick(
            [
                f"{who} is comparing two suppliers for {old} {item} needed at the {site} {event}.",
                f"For the {event} in {site}, {who} has a shopping list with one entry: {old} {item}.",
                f"The organizers of the {site} {event} have asked {who} to price an order of {old} {item}.",
            ]
        ),
        [
            quote(a, rate, larger),
            quote(b, rate + diff, fee),
            pick(
                [
                f"{who} must buy all {old} in one shipment from either {a} or {b}. Both quotes include tax.",
                    f"Both shops can deliver all {old} {item} together. No extra costs apply, and {who} cannot split the order.",
                ]
            ),
        ],
        pick(
            [
                f"Which supplier should {who} use to spend less in total?",
                f"Whose delivered price is lower for {old} {item}?",
                f"Which shop offers {who} the cheaper deal after delivery?",
            ]
        ),
        work(old),
        pick(
            [
                f"The {event} committee revises the quantity from {old} to {new} {item}. Both suppliers honor their quoted rates.",
                f"With a revised list in hand, {who} now needs {new} {item} instead of {old}. Only the quantity changes.",
                f"The final order for {site} turns out to be {new} {item}. Both offers still stand.",
            ]
        ),
        pick(
            [
                f"Which shop costs less for {new} units?",
                f"Who offers {who} the lower total now?",
                f"Which supplier is cheaper for the revised {event} order?",
            ]
        ),
        work(new),
    )


def _slots(r, flip):
    pick = r.choice
    who, site = pick(_NAMES), pick(_PLACES)
    room, job = pick(
        [
            ("recording booth", "audition"),
            ("sports hall", "game"),
            ("photo studio", "portrait session"),
            ("practice room", "lesson"),
            ("community kitchen", "demonstration"),
            ("gallery", "guided tour"),
            ("lecture hall", "talk"),
            ("theater", "rehearsal"),
            ("radio studio", "interview"),
            ("craft tent", "workshop"),
        ]
    )
    length = pick([12, 15, 18, 20, 25, 30, 35, 40])
    gap = pick([3, 4, 5, 6, 8, 10])
    start = r.randint(8, 13) * 60 + pick([0, 15, 30, 45])
    end = start + r.randrange(155, 301, 5)
    step = length + gap

    def solve(t):
        return (t - start + gap) // step

    new = _edit(r, end, range(end - step, end + step + 1, 5), solve, flip)

    def clock(t):
        return f"{t // 60:02d}:{t % 60:02d}"

    def work(t):
        n = solve(t)
        finishes = list(range(start + length, t + 1, step))
        assert len(finishes) == n
        last = finishes[-1]
        span = pick(
            [
                f"From {clock(start)} to {clock(t)} there are {t - start} minutes available.",
                f"The booking runs for {t - start} minutes, ending at {clock(t)}.",
            ]
        )
        used = pick(
            [
                f"The {n} {job}s take {n * length} minutes, and {n - 1} breaks of {gap} minutes add {(n - 1) * gap}.",
                f"Allow {n * length} minutes for {n} full {job}s plus {(n - 1) * gap} minutes for the {n - 1} gaps.",
                f"Running {n} slots uses {n} times {length} minutes plus {n - 1} times {gap} for breaks.",
            ]
        )
        limit = pick(
            [
                f"That puts the last finish at {clock(last)}. Another {job} after a break would end at {clock(last + step)}, too late.",
                f"That leaves {t - last} minutes at the end, short of the {step} needed for a break and another {job}.",
            ]
        )
        return f"{n} {job}s", f"{span} {used} {limit}"

    return _story(
        r,
        "booking_window",
        pick(
            [
                f"{who} has booked the {site} {room} for a series of {job}s, one at a time.",
                f"The {room} at {site} has a waiting list for {job}s. {who} is filling a single block of time.",
            ]
        ),
        [
            pick(
                [
                    f"The doors open at {clock(start)}, and everyone must be out by {clock(end)} that day.",
                    f"{who} can use the space from {clock(start)} until the reservation expires at {clock(end)}.",
                ]
            ),
            pick(
                [
                    f"Each {job} lasts {length} minutes, with a {gap}-minute break between consecutive bookings.",
                    f"The schedule requires {gap} minutes between {job}s, and each one runs for exactly {length} minutes.",
                ]
            ),
            pick(
                [
                    f"No setup time is needed before the first {job} or cleanup time after the last one.",
                    f"The first {job} can start immediately, and the final {job} can finish right at closing.",
                ]
            ),
        ],
        pick(
            [
                f"How many complete {job}s can {who} fit into the reservation at most?",
                f"What is the greatest number of {job}s the {room} can accommodate during this booking?",
            ]
        ),
        work(end),
        pick(
            [
                f"The manager sends {who} a correction: the booking ends at {clock(new)}, not {clock(end)}. The start is still {clock(start)}.",
                f"Now suppose {who} gets a revised closing time of {clock(new)} for the {room}, still opening at {clock(start)}.",
            ]
        ),
        pick(
            [
                f"How many full {job}s can go on the schedule now?",
                f"What is the new maximum for {who}'s booking?",
            ]
        ),
        work(new),
    )


def _kits(r, flip):
    pick = r.choice
    who, site = pick(_NAMES), pick(_PLACES)
    event, kit, a, b = pick(
        [
            ("craft club", "bracelet", "blue beads", "gold beads"),
            ("flower market", "bouquet", "roses", "lilies"),
            ("bakery", "sampler", "oat cookies", "lemon bars"),
            ("school store", "pencil case", "pencils", "erasers"),
            ("toy library", "building set", "wooden blocks", "arches"),
            ("stationery shop", "writing set", "note cards", "envelopes"),
            ("game night", "game kit", "green tokens", "white tokens"),
            ("garden club", "starter tray", "basil plants", "mint plants"),
            ("farm stand", "fruit bag", "apples", "pears"),
            ("sewing circle", "repair kit", "buttons", "thread spools"),
        ]
    )
    if r.getrandbits(1):
        a, b = b, a
    x, y = r.sample(range(2, 9), 2)
    cap = r.randint(8, 36)
    fixed = cap * y + r.randrange(y)
    low = max(3, cap - 5) * x
    choices = range(low, (cap + 5) * x)
    count = pick(choices)

    def solve(n):
        return min(n // x, fixed // y)

    new = _edit(r, count, choices, solve, flip)

    def work(n):
        k = solve(n)
        assert k * x <= n and k * y <= fixed
        assert (k + 1) * x > n or (k + 1) * y > fixed
        parts = []
        for qty, name, size in [(n, a, x), (fixed, b, y)]:
            full, rest = divmod(qty, size)
            parts.append(
                pick(
                    [
                        f"At {size} per {kit}, {qty} {name} cover {full} complete portions with {rest} left over.",
                        f"Dividing {qty} {name} into groups of {size} gives {full} full groups and a remainder of {rest}.",
                        f"For the {name}, the whole number of portions is {full}, since {qty} equals {full} times {size} plus {rest}.",
                    ]
                )
            )
        r.shuffle(parts)
        if n // x == cap:
            why = f"Both counts reach {k}, and neither supply stretches to {k + 1} {kit}s."
        else:
            limit = a if n // x < cap else b
            why = pick(
                [
                    f"The {limit} run short first, setting the limit at {k} {kit}s.",
                    f"Each {kit} needs both kinds, so the {limit} cap production at {k} {kit}s.",
                ]
            )
        return f"{k} {kit}s", " ".join([*parts, why])

    recipe = [f"{x} {a}", f"{y} {b}"]
    inventory = [f"{count} {a}", f"{fixed} {b}"]
    r.shuffle(recipe)
    r.shuffle(inventory)
    return _story(
        r,
        "paired_supplies",
        pick(
            [
                f"At the {site} {event}, {who} is putting together identical {kit}s for visitors to take home.",
                f"{who} has offered to assemble {kit}s for a giveaway at the {event} in {site}.",
                f"The {site} {event} wants a count of finished {kit}s. {who} has taken stock for the day.",
            ]
        ),
        [
            pick(
                [
                    f"The sample {kit} calls for {recipe[0]} along with {recipe[1]}, and every {kit} must match it.",
                    f"To finish one {kit}, {who} needs exactly {recipe[0]} and {recipe[1]}.",
                ]
            ),
            pick(
                [
                f"Only {inventory[0]} and {inventory[1]} are available. The {event} has no spare stock.",
                    f"On the worktable are {inventory[0]} in one bin and {inventory[1]} in the other.",
                ]
            ),
            pick(
                [
                    f"Everything else is plentiful, but {who} cannot substitute {a} for {b} or vice versa.",
                    f"There is plenty of packaging. Any incomplete {kit} must be set aside by {who}.",
                ]
            ),
        ],
        pick(
            [
                f"How many complete {kit}s can {who} make at most from these supplies?",
                f"How many {kit}s can {who} give away with the supplies at {site} if nothing goes to waste?",
            ]
        ),
        work(count),
        pick(
            [
                f"A fresh inventory puts the number of {a} at {new} instead of {count}. The bin of {b} still holds {fixed}.",
                f"After checking the bin of {a}, {who} replaces the original count of {count} with {new}. The tally of {b} stands.",
                f"Now give {who} {new} {a} in place of the original {count}, leaving the supply of {b} alone.",
            ]
        ),
        pick(
            [
                f"How many {kit}s can {who} finish now?",
                f"With this supply of {a}, what is the maximum output?",
            ]
        ),
        work(new),
    )


def _fees(r, flip):
    pick = r.choice
    who, site = pick(_NAMES), pick(_PLACES)
    service, unit = pick(
        [
            ("canoe rental", "hour"),
            ("practice studio", "hour"),
            ("pottery wheel rental", "hour"),
            ("bike hire", "hour"),
            ("costume rental", "day"),
            ("camera rental", "day"),
            ("tool library", "day"),
            ("piano room", "hour"),
            ("campground", "night"),
            ("guest cabin", "night"),
            ("booth rental", "day"),
            ("recording space", "hour"),
        ]
    )
    included = r.randint(2, 4)
    rate = r.randint(3, 14)
    base = rate * included + r.randint(2, 18)
    top = r.randint(3, 6)
    ceiling = base + top * rate - r.randrange(rate)
    choices = range(1, included + top + 4)

    def solve(n):
        return min(ceiling, base + rate * max(0, n - included))

    # Interior prices occur for only one duration. Both end bands have room to move.
    old = pick([i for i in choices if i <= included or i >= included + top])
    new = _edit(r, old, choices, solve, flip)

    def duration(n):
        return f"{n} {unit}" + ("s" if n != 1 else "")

    def work(n):
        charge = solve(n)
        check = base
        for _ in range(included, n):
            check += min(rate, ceiling - check)
        assert check == charge
        extra = n - included
        if extra <= 0:
            why = pick(
                [
                    f"The initial ${base} already covers up to {duration(included)}. A booking of {duration(n)} fits inside that allowance. With nothing extra for {who} to pay, the bill stays at ${base}, safely below the ${ceiling} limit.",
                    f"The request for {duration(n)} fits within the first {duration(included)}. The minimum bill at {site} is ${base} even for a short booking. Since ${base} is less than the maximum of ${ceiling}, the price cap saves {who} nothing.",
                ]
            )
        else:
            raw = base + rate * extra
            why = pick(
                [
                    f"Subtract the included {duration(included)} from {duration(n)}. Billing {who} for {duration(extra)} at ${rate} per {unit} adds ${rate * extra} to the ${base} starting price, bringing it to ${raw}.",
                    f"After the first {duration(included)}, {who} owes for {duration(extra)} at the extra rate. That works out to ${base} plus {extra} times ${rate}, or ${raw} before applying the limit.",
                ]
            )
            if raw > ceiling:
                why += f" The ${ceiling} maximum cuts ${raw - ceiling} off that figure."
            else:
                why += f" The total does not exceed ${ceiling}, so {who} pays ${raw}."
        return f"${charge}", why

    return _story(
        r,
        "booking_fee",
        pick(
            [
            f"{who} is pricing a reservation for the {service} at {site} for one uninterrupted period.",
                f"Before confirming a reservation, {who} reads the rate sheet for the {service} in {site}.",
            ]
        ),
        [
            pick(
                [
                    f"The basic fee of ${base} covers up to {duration(included)}. Even if {who} uses less time, the desk keeps all ${base}.",
                    f"Every booking starts at ${base}, which buys the first {duration(included)}. The desk offers no partial refund for unused {unit}s.",
                ]
            ),
            pick(
                [
                    f"Beyond the allowance the desk charges ${rate} for each additional {unit} that {who} reserves.",
                    f"Each extra {unit} outside the basic period costs another ${rate}.",
                ]
            ),
            pick(
                [
                    f"The most anyone pays per reservation is ${ceiling}, including the basic fee of ${base}. No other charges apply at {site}.",
                    f"A price ceiling of ${ceiling} applies to the entire bill at {site}, including the starting fee of ${base}.",
                ]
            ),
        ],
        pick(
            [
                f"For a reservation lasting {duration(old)}, how much will {who} pay in total?",
                f"What price should {who} expect for {duration(old)} under these terms?",
            ]
        ),
        work(old),
        pick(
            [
                f"The time request was entered incorrectly. {who} actually wants {duration(new)} rather than {duration(old)} at the {service}.",
                f"{who} revises the reservation from {duration(old)} to {duration(new)} without changing the rate plan at {site}.",
            ]
        ),
        pick(
            [
                f"How much does the {site} desk charge for this booking?",
                f"What is the total cost to {who} this time?",
            ]
        ),
        work(new),
    )
