# SPDX-License-Identifier: Apache-2.0
"""Short, self-contained English reasoning lessons. No corpus or global RNG."""

import itertools
from random import Random

__all__ = ["lesson"]


_NAMES = [
    "Ada",
    "Alex",
    "Alma",
    "Amos",
    "Anita",
    "Anton",
    "April",
    "Ari",
    "Arun",
    "Asha",
    "Ben",
    "Blair",
    "Bruno",
    "Cara",
    "Celia",
    "Chen",
    "Cody",
    "Cora",
    "Dale",
    "Dana",
    "David",
    "Dean",
    "Diego",
    "Dina",
    "Eli",
    "Ella",
    "Elsa",
    "Emma",
    "Eric",
    "Eva",
    "Felix",
    "Fern",
    "Finn",
    "Flora",
    "Grace",
    "Gus",
    "Hana",
    "Hugo",
    "Ian",
    "Ida",
    "Inez",
    "Iris",
    "Isaac",
    "Ivan",
    "Jack",
    "Jade",
    "James",
    "Jane",
    "Joel",
    "John",
    "Jonah",
    "Joy",
    "Juan",
    "Julia",
    "Kai",
    "Kira",
    "Leo",
    "Leon",
    "Lily",
    "Luis",
    "Mara",
    "Max",
    "Maya",
    "Mia",
    "Milo",
    "Mina",
    "Nate",
    "Nina",
    "Noor",
    "Nora",
    "Omar",
    "Oscar",
    "Otto",
    "Paul",
    "Pia",
    "Ravi",
    "Remy",
    "Rosa",
    "Ruby",
    "Ruth",
    "Sam",
    "Sara",
    "Tessa",
    "Theo",
    "Tina",
    "Tom",
    "Vera",
    "Victor",
    "Will",
    "Zoe",
]

_PLACES = [
    "abbey",
    "aquarium",
    "arena",
    "bakery",
    "bandstand",
    "bank",
    "barn",
    "bookshop",
    "bridge",
    "cafe",
    "campsite",
    "chapel",
    "cinema",
    "clinic",
    "courthouse",
    "dairy",
    "depot",
    "dock",
    "farm",
    "ferry",
    "firehouse",
    "florist",
    "fountain",
    "gallery",
    "garage",
    "garden",
    "greenhouse",
    "gym",
    "harbor",
    "hotel",
    "inn",
    "kiosk",
    "lake",
    "library",
    "lighthouse",
    "lodge",
    "market",
    "mill",
    "museum",
    "orchard",
    "park",
    "pavilion",
    "pier",
    "playground",
    "pond",
    "pool",
    "port",
    "observatory",
    "quarry",
    "ranch",
    "school",
    "shelter",
    "shop",
    "square",
    "stadium",
    "station",
    "studio",
    "theater",
    "tower",
    "trailhead",
    "tunnel",
    "university",
    "vineyard",
    "warehouse",
    "watermill",
    "workshop",
]

_ITEMS = [
    "apron",
    "atlas",
    "backpack",
    "basket",
    "blanket",
    "bracelet",
    "brush",
    "camera",
    "cap",
    "coat",
    "compass",
    "cooler",
    "dictionary",
    "drum",
    "flute",
    "folder",
    "guitar",
    "hammer",
    "hat",
    "helmet",
    "jacket",
    "kettle",
    "kite",
    "lamp",
    "lantern",
    "laptop",
    "lunchbox",
    "map",
    "mug",
    "notebook",
    "painting",
    "pen",
    "phone",
    "pillow",
    "radio",
    "ruler",
    "scarf",
    "sketchbook",
    "sweater",
    "tent",
    "towel",
    "tripod",
    "umbrella",
    "vase",
    "violin",
    "wallet",
    "watch",
    "whistle",
]

_COLORS = [
    "red",
    "blue",
    "green",
    "yellow",
    "white",
    "black",
    "purple",
    "orange",
    "silver",
    "gold",
    "pink",
    "brown",
]


class _Deck:
    """Draw visible, recoverable choices without replacement within a list.

    Each choice consumes one mixed-radix digit. The multiplier is prime and
    larger than every radix, so it permutes the ranks modulo their product.
    Other details, including question order, are free to vary independently.
    """

    def __init__(self, rank, family):
        self.rank = rank * 1_000_000_007 + 982_451_653 * (family + 1)

    def take(self, pool, count):
        pool = list(pool)
        result = []
        for _ in range(count):
            self.rank, index = divmod(self.rank, len(pool))
            result.append(pool.pop(index))
        return result


def _render(r, document, questions, change):
    r.shuffle(questions)
    questions.append(change)
    q, a = r.choice((("Question", "Answer"),) * 4 + (("Q", "A"), ("Question", "Reply")))
    sections = [document]
    for prompt, answer, reason in questions:
        sections.append(f"{q}: {prompt}\n{a}: {answer}. {reason}.")
    return "\n\n".join(sections)


def _deliveries(r, deck):
    # Preserve the order of the two independent lists, not their pairing.
    people = deck.take(_NAMES, 4)
    places = deck.take(_PLACES, 4)
    items = r.sample(_ITEMS, 4)
    routes = r.sample(people, 4)
    loads = dict(zip(people, items))
    stops = dict(zip(routes, places))
    cargo = r.choice(
        (
            "{p} took the {i}",
            "{p} loaded the {i}",
            "{p} is carrying the {i}",
        )
    )
    route = r.choice(
        (
            "{p} goes to the {s}",
            "{p} heads to the {s}",
            "{p} serves the {s}",
        )
    )
    bags = "; ".join(cargo.format(p=p, i=loads[p]) for p in people)
    trips = "; ".join(route.format(p=p, s=stops[p]) for p in routes)
    intro = r.choice(
        (
            "Each driver drops off everything in the van at one stop.",
            "The volunteers each have a single stop for all their cargo.",
            "Each courier delivers the entire load to one address.",
        )
    )
    lists = [f"Loading record: {bags}.", f"Route sheet: {trips}."]
    r.shuffle(lists)
    x, y, z, other = r.sample(people, 4)
    i, j, k = loads[x], loads[y], loads[z]
    a, b, c = stops[x], stops[y], stops[z]
    questions = [
        (
            r.choice(
                (
                    f"Where will the {i} end up?",
                    f"Which stop gets the {i}?",
                    f"Where should someone wait for the {i}?",
                )
            ),
            f"The {a}",
            f"{x} has it and is bound for the {a}",
        ),
        (
            r.choice(
                (
                    f"What will arrive at the {b}?",
                    f"Which item goes to the {b}?",
                    f"What should the staff expect at the {b}?",
                )
            ),
            f"The {j}",
            f"{y} makes that stop and carries the {j}",
        ),
        (
            r.choice(
                (
                    f"Who is taking the {k} to the {c}?",
                    f"Who should sign for loading the item meant for the {c}?",
                )
            ),
            z,
            f"The route to the {c} belongs to {z}, who has the {k}",
        ),
    ]
    if r.randrange(2):
        change = (
            f"Suppose {x} hands the {i} to {other} before departure. Where does it go now?",
            f"The {stops[other]}",
            f"It travels with {other} to the {stops[other]}",
        )
    else:
        change = (
            f"If the {j} moves from {y}'s van to {other}'s, where will it be delivered?",
            f"The {stops[other]}",
            f"{other} now carries it and still serves the {stops[other]}",
        )
    return _render(r, intro + "\n" + "\n".join(lists), questions, change)


# A measured outcome and two independent settings. The observations describe
# these trials only; they need not establish a general causal law.
_EXPERIMENTS = (
    (
        "how long sugar took to dissolve",
        "seconds",
        "water temperature",
        ("cool water", "warm water"),
        "stirring speed",
        ("slow stirring", "fast stirring"),
    ),
    (
        "how far a cart rolled",
        "centimeters",
        "track surface",
        ("smooth track", "rough track"),
        "ramp height",
        ("low ramp", "high ramp"),
    ),
    (
        "how long a cloth took to dry",
        "minutes",
        "air movement",
        ("still air", "moving air"),
        "cloth material",
        ("cotton", "linen"),
    ),
    (
        "how tall bean plants grew in three weeks",
        "millimeters",
        "soil type",
        ("sandy soil", "clay soil"),
        "light level",
        ("dim light", "bright light"),
    ),
    (
        "how high a ball bounced",
        "centimeters",
        "floor material",
        ("wood floor", "tile floor"),
        "ball type",
        ("rubber ball", "foam ball"),
    ),
    (
        "how long ice took to melt",
        "minutes",
        "cup material",
        ("paper cup", "metal cup"),
        "ice shape",
        ("ice cube", "ice sphere"),
    ),
)


def _experiments(r, deck):
    labels = deck.take("ABCDEFGHJKLMNPQRSTUVWXYZ", 4)
    values = deck.take(range(24, 96), 4)
    outcome, unit, factor, first, other_factor, second = r.choice(_EXPERIMENTS)
    if r.randrange(2):
        first, second = second, first
        factor = other_factor
    cells = [(a, b) for a in first for b in second]
    r.shuffle(cells)
    records = dict(zip(labels, cells))
    scores = dict(zip(labels, values))
    intro = r.choice(
        (
            f"A class measured {outcome}. Only two conditions varied.",
            f"Lab notes on {outcome}. The team kept all unlisted conditions constant.",
            f"Students tested {outcome}. Apart from the two settings shown, the trials were alike.",
        )
    )
    rows = [f"Trial {t}: {a}, {b}, {scores[t]} {unit}." for t, (a, b) in records.items()]
    high = r.choice((True, False))
    order = sorted(labels, key=scores.get, reverse=high)
    best, next_best = order[:2]
    extreme = "largest" if high else "smallest"
    match = r.choice(order[2:])
    a, b = records[match]
    base = next(t for t, (x, y) in records.items() if y == b and x != a)
    fixed = r.choice(first)
    u, v = [t for t in labels if records[t][0] == fixed]
    lo, hi = sorted((scores[u], scores[v]))
    delta = hi - lo
    amount = unit if delta != 1 else unit[:-1]
    questions = [
        (
            r.choice(
                (
                    f"Which trial should we pair with {base} to test only {factor}?",
                    f"Which trial changes just {factor} compared with {base}?",
                )
            ),
            f"Trial {match}",
            f"Both use {b}, but {records[base][0]} changes to {a}",
        ),
        (
            r.choice(
                (
                    f"How far apart were the two readings with {fixed}?",
                    f"With {fixed}, how much did the results differ?",
                )
            ),
            f"{delta} {amount}",
            f"Trials {u} and {v} used {fixed}; {hi} minus {lo} is {delta}",
        ),
        (
            r.choice(
                (
                    f"Which trial had the {extreme} reading?",
                    f"Where was the {extreme} value recorded?",
                )
            ),
            f"Trial {best}",
            f"Its {scores[best]} {unit} was the {extreme} of the four",
        ),
    ]
    correction = scores[next_best] + (-1 if high else 1) * r.randint(2, 12)
    change = (
        (
            f"If the reading for {best} were corrected to {correction} {unit}, "
            f"which trial would have the {extreme} value?"
        ),
        f"Trial {next_best}",
        f"At {scores[next_best]} {unit}, {next_best} would now rank first",
    )
    return _render(r, "\n".join([intro] + rows), questions, change)


_COMPASS = ("north", "east", "south", "west")


def _diagonal(i, j):
    return _COMPASS[i] + _COMPASS[j] if i % 2 == 0 else _COMPASS[j] + _COMPASS[i]


def _directions(r, deck):
    places = deck.take(_PLACES, 5)
    a, b, c, d, e = places
    i = r.randrange(4)
    j = (i + r.choice((-1, 1))) % 4
    k = r.choice((i, i ^ 2))
    last = r.choice((j, j ^ 2))
    headings = [_COMPASS[h] for h in (i, j, k, last)]
    lengths = r.sample(range(2, 13), 4)
    unit = r.choice(("blocks", "kilometers", "miles"))
    intro = r.choice(
        (
            f"The marked route starts at the {a}.",
            f"A walker sets out from the {a} with these instructions.",
            f"The first stop on the map is the {a}.",
        )
    )
    line = r.choice(
        (
            "Go {n} {unit} {h} to the {p}.",
            "Walk {h} for {n} {unit} to reach the {p}.",
            "Continue {n} {unit} {h} to the {p}.",
        )
    )
    steps = [
        line.format(n=n, unit=unit, h=h, p=p) for n, h, p in zip(lengths, headings, places[1:])
    ]
    # Read the first bend in whichever direction makes its answer distinct
    # from both versions of the second bend.
    if i == k:
        start, end, u, v = c, a, j ^ 2, i ^ 2
    else:
        start, end, u, v = a, c, i, j
    left = r.randrange(2)
    x, y, z = lengths[left : left + 3]
    questions = [
        (
            f"In which direction is the {end} from the {start}?",
            _diagonal(u, v).capitalize(),
            f"Going from the {start} via the {b} takes you {_COMPASS[u]} and then {_COMPASS[v]}",
        ),
        (
            r.choice(
                (
                    f"Where is the {e} relative to the {c}?",
                    f"Which way is the {e} as seen from the {c}?",
                )
            ),
            _diagonal(k, last).capitalize(),
            f"The two legs through the {d} go {headings[2]} and {headings[3]}",
        ),
        (
            f"How far is it along the route from the {places[left]} to the {places[left + 3]}?",
            f"{x + y + z} {unit}",
            f"Those three legs add up to {x} + {y} + {z} = {x + y + z}",
        ),
    ]
    opposite = _COMPASS[last ^ 2]
    change = (
        (
            f"Suppose the last leg went {opposite} instead of {headings[3]}. "
            f"Where would the {e} be relative to the {c}?"
        ),
        _diagonal(k, last ^ 2).capitalize(),
        f"The {headings[2]} leg stays the same, but the final turn takes you {opposite}",
    )
    return _render(r, " ".join([intro] + steps), questions, change)


def _pair(r, a, b):
    if r.randrange(2):
        a, b = b, a
    return f"The {a} and the {b}"


def _networks(r, deck):
    sites = deck.take(_PLACES, 4)
    lines = deck.take(_COLORS, 2)
    device, control, effect = r.choice(
        (
            ("a lamp", "switch", "light up"),
            ("a sprinkler", "valve", "spray water"),
            ("a speaker", "switch", "play music"),
            ("a fan", "switch", "spin"),
        )
    )
    intro = (
        r.choice(
            (
                f"Each site has {device}. It will {effect} only when both its line and its local {control} are on.",
                f"Each site has {device}. To make it {effect}, both the line and the local {control} must be on.",
            )
        )
        + " Nothing else affects it."
    )
    live = r.randrange(2)
    rows = []
    local = []
    for n, color in enumerate(lines):
        p, q = sites[2 * n : 2 * n + 2]
        state = "on" if n == live else "off"
        rows.append(f"The {color} line serves the {p} and the {q}. It is {state}.")
        local.append(r.sample((p, q), 2))
    a, b = local[live]
    c, d = local[1 - live]
    on = _pair(r, a, c)
    off = _pair(r, b, d)
    controls = [
        f"{on} have their local {control}es on."
        if control == "switch"
        else f"{on} have their local valves on.",
        f"{off} have theirs off.",
    ]
    active, idle = lines[live], lines[1 - live]
    questions = [
        (
            f"Where will the device {effect} now?",
            f"The {a}",
            f"Only the {a} has its own {control} on and a live line",
        ),
        (
            r.choice(
                (
                    "Which site has two separate reasons for being idle?",
                    "Which site needs two controls turned on to work?",
                )
            ),
            f"The {d}",
            f"Both its local {control} and the {idle} line are off",
        ),
        (
            r.choice(
                (
                    "Which two sites each lack just one condition?",
                    "Which two idle sites could each be started with a single change?",
                )
            ),
            _pair(r, b, c),
            f"The {b} needs its {control} on; the {c} needs the {idle} line on",
        ),
    ]
    if r.randrange(2):
        change = (
            f"If we turn on just the {idle} line, where will the devices {effect}?",
            _pair(r, a, c),
            f"Both lines will be on, so only the local {control} settings matter",
        )
    else:
        change = (
            f"If we turn on the local {control} at the {b}, where will the devices {effect}?",
            _pair(r, a, b),
            f"Both sites on the {active} line will then have local power"
            if control == "switch"
            else f"Both sites on the {active} line will then have open valves",
        )
    return _render(r, " ".join([intro] + rows + controls), questions, change)


_DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def _speech(r, deck):
    speaker, listener = deck.take(_NAMES, 2)
    first, second = deck.take(_ITEMS, 2)
    (site,) = deck.take(_PLACES, 1)
    (today,) = deck.take(_DAYS, 1)
    offset = r.choice((-2, -1, 1, 2))
    when = {
        -2: "the day before yesterday",
        -1: "yesterday",
        1: "tomorrow",
        2: "the day after tomorrow",
    }[offset]
    day = _DAYS.index(today)
    new = (day + r.choice((-2, -1, 1, 2))) % 7
    opening = r.choice(
        (
            f"On {today}, {speaker} said to {listener},",
            f"On {today}, {speaker} sent this message to {listener}:",
            f"On {today}, {speaker} wrote to {listener},",
        )
    )
    if offset < 0:
        quote = (
            f"Remember our meeting at the {site} {when}? "
            f"I brought your {first} back and you returned my {second}."
        )
        verb, event = "brought", "did they meet"
    else:
        quote = r.choice(
            (
                f"Let's meet at the {site} {when}. I'll bring your {first}. Please bring my {second}.",
                f"When we meet at the {site} {when}, you can return my {second} and I'll return your {first}.",
            )
        )
        verb, event = "will bring", "are they planning to meet"
    document = f'{opening} "{quote}"'
    if offset > 0:
        document += f" {listener} agreed."
    person, item, clause = r.choice(
        (
            (speaker, first, f'The word "I" refers to {speaker}'),
            (listener, second, f"{listener} is the person being addressed"),
        )
    )
    who, thing, word = r.choice(((listener, first, "your"), (speaker, second, "my")))
    action = f"did {person} bring" if offset < 0 else f"will {person} bring"
    questions = [
        (
            f"What {action} back to the {site}?",
            f"The {item}",
            f"{clause}, so {person} {verb} the {item}",
        ),
        (
            r.choice((f"Who owns the {thing}?", f"Whose {thing} is mentioned?")),
            who,
            f'In "{word} {thing}," the owner is the {"listener" if word == "your" else "speaker"}, {who}',
        ),
        (
            f"On what day {event}?",
            _DAYS[(day + offset) % 7],
            (
                f"Count {abs(offset)} {'day' if abs(offset) == 1 else 'days'} "
                f'{"back" if offset < 0 else "forward"} from {today} for "{when}"'
            ),
        ),
    ]
    change = (
        f"If the same words were said on {_DAYS[new]} instead, which day would the meeting fall on?",
        _DAYS[(new + offset) % 7],
        f'"{when.capitalize()}" would be measured from {_DAYS[new]}',
    )
    return _render(r, document, questions, change)


def _clock(minutes):
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _travel(r, deck):
    (rider,) = deck.take(_NAMES, 1)
    origin, destination = deck.take(_PLACES, 2)
    lines = [s.capitalize() for s in deck.take(_COLORS, 4)]
    bus = r.choice(("bus", "tram", "shuttle"))
    times = [r.randint(15, 53) * 20]
    for _ in range(3):
        times.append(times[-1] + r.choice((8, 10, 12, 15, 20, 25)))
    durations = r.sample(range(12, 52), 4)
    fast = durations.index(min(durations))
    first, changed = r.sample([i for i in range(4) if i != fast], 2)
    walk = r.randint(3, 21)

    def start_for(i):
        previous = times[i - 1] if i else times[0] - 15
        return r.randint(previous + 1, times[i]) - walk

    start, new_start = start_for(first), start_for(changed)
    stop = start + walk
    intro = r.choice(
        (
            f"{rider} leaves home at {_clock(start)} and walks {walk} minutes to the {origin}.",
            f"At {_clock(start)}, {rider} starts the {walk}-minute walk to the {origin}.",
        )
    )
    intro += (
        f" The only {bus} options from there to the {destination} are below. "
        "Boarding is allowed right up to the departure time."
    )
    rows = [
        f"{line}: leaves at {_clock(t)}, rides for {n} minutes."
        for line, t, n in zip(lines, times, durations)
    ]
    r.shuffle(rows)
    trip = r.choice([i for i in range(4) if i != first])
    arrives = _clock(times[trip] + durations[trip])
    questions = [
        (
            r.choice(
                (
                    f"Which {bus} can {rider} catch first?",
                    f"What is the first available line for {rider}?",
                )
            ),
            lines[first],
            f"{rider} gets there at {_clock(stop)}; the first departure at or after that is {_clock(times[first])}",
        ),
        (
            f"When does the {lines[trip]} {bus} reach the {destination}?",
            arrives,
            f"Add {durations[trip]} minutes to {_clock(times[trip])} to get {arrives}",
        ),
        (
            r.choice(
                (
                    "Which line has the shortest ride, ignoring the wait?",
                    "Which line takes the least time on board?",
                )
            ),
            lines[fast],
            f"Its {durations[fast]} minutes is the shortest travel time listed",
        ),
    ]
    change = (
        f"If {rider} left home at {_clock(new_start)} instead, which {bus} could {rider} catch first?",
        lines[changed],
        f"The same walk ends at {_clock(new_start + walk)}, in time for {_clock(times[changed])}",
    )
    return _render(r, "\n".join([intro] + rows), questions, change)


def _tickets(r, deck):
    people = deck.take(_NAMES, 4)
    (venue,) = deck.take(_PLACES, 1)
    low, high = r.randint(10, 17), r.choice((55, 60, 62, 65, 70))
    child = r.randint(4, 10)
    senior = child + r.randint(2, 6)
    full = senior + r.randint(3, 9)
    ages = [r.randint(4, low - 1), low, r.randint(low + 1, high - 1), high]
    r.shuffle(ages)

    def price(age):
        return child if age < low else senior if age >= high else full

    prices = [price(age) for age in ages]
    rules = [f"Anyone under {low} pays ${child}.", f"Anyone aged {high} or older pays ${senior}."]
    r.shuffle(rules)
    rules.append(f"Everyone else pays ${full}.")
    show = r.choice(("a play", "a concert", "a magic show", "a dance show", "a film screening"))
    intro = f"Four friends each need a ticket for {show} near the {venue}."
    group = ", ".join(f"{p} is {age}" for p, age in zip(people, ages))
    target = ages.index(r.choice((low, high)))
    who = people[target]
    corrected = ages[target] - r.randint(1, 3)
    cheap = prices.index(min(prices))
    questions = [
        (
            r.choice((f"What is the price for {who}?", f"How much does {who} pay?")),
            f"${prices[target]}",
            f"At {low}, {who} is no longer under {low} and is still below {high}"
            if ages[target] == low
            else f"The lower price for older guests begins at exactly {high}",
        ),
        (
            r.choice(("Who pays the least?", "Who gets the cheapest ticket?")),
            people[cheap],
            f"Only {people[cheap]} is under {low}, so only that ticket costs ${child}",
        ),
        (
            r.choice(
                ("What do the four tickets cost together?", "How much does the whole group owe?")
            ),
            f"${sum(prices)}",
            f"Two tickets at ${full}, one at ${child} and one at ${senior} total ${sum(prices)}",
        ),
    ]
    change = (
        f"If {who} were {corrected} instead, what would that ticket cost?",
        f"${price(corrected)}",
        f"That age is below {low}, so the youngest rate applies"
        if corrected < low
        else f"At {corrected}, the regular rate applies because {low} <= {corrected} < {high}",
    )
    return _render(r, " ".join([intro] + rules + [group + "."]), questions, change)


def _order(r, deck):
    people = deck.take(_NAMES, 5)
    intro = r.choice(
        (
            "Five neighbors line up at the ticket window. Nobody else is in line.",
            "There are exactly five people waiting to board a boat, in a single line.",
            "Five volunteers form one line outside the hall. Here is what we know about the whole line.",
            "A photographer arranges five people in one line, all facing the same way.",
        )
    )
    clues = []
    for a, b in itertools.pairwise(people):
        clues.append(
            r.choice(
                (
                    f"{a} is ahead of {b}.",
                    f"{b} stands behind {a}.",
                    f"{b} is farther back than {a}.",
                    f"{a} is closer to the front than {b}.",
                )
            )
        )
    r.shuffle(clues)
    pos = r.randint(1, 3)
    dropped = r.randrange(pos)
    ordinal = ("first", "second", "third", "fourth", "fifth")[pos]
    target = r.choice([i for i in range(5) if i not in (pos, pos + 1)])
    neighbor = r.choice([i for i in (target - 1, target + 1) if 0 <= i < 5])
    side = "ahead of" if target < neighbor else "behind"
    x, y = sorted(r.choice(((0, 2), (0, 3), (0, 4), (1, 3), (1, 4), (2, 4))))
    middle = ", ".join(people[x + 1 : y])
    count = ("None", "One", "Two", "Three")[y - x - 1]
    questions = [
        (
            f"Who is {ordinal} from the front?",
            people[pos],
            "The clues give this order from front to back: " + ", ".join(people),
        ),
        (
            f"Who is immediately {side} {people[neighbor]}?",
            people[target],
            f"Putting the comparisons together leaves no one between {people[target]} and {people[neighbor]}",
        ),
        (
            f"How many people stand between {people[x]} and {people[y]}?",
            count,
            f"Reading from the front, the intervening names are {middle}"
            if y - x > 2
            else f"Only {middle} stands between them",
        ),
    ]
    change = (
        f"If {people[dropped]} leaves and everyone else keeps their order, who is {ordinal} now?",
        people[pos + 1],
        f"{people[dropped]} was ahead of {people[pos + 1]}, who moves up one place",
    )
    return _render(r, " ".join([intro] + clues), questions, change)


_FAMILIES = (
    ("deliveries", _deliveries),
    ("experiments", _experiments),
    ("directions", _directions),
    ("networks", _networks),
    ("speech", _speech),
    ("travel", _travel),
    ("tickets", _tickets),
    ("order", _order),
)


def lesson(seed: int) -> tuple[str, str]:
    """Return a family and a complete lesson. Use consecutive nonnegative seeds.

    The visible document choices are injective within a 32-bit seed block.
    Higher blocks are supported but not guaranteed disjoint.
    """
    # Reversible mixing within a block avoids periodic family choices even
    # when different workers generate interleaved sequences of seeds.
    block, x = divmod(seed, 1 << 32)
    x = ((x ^ (x >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
    x = ((x ^ (x >> 15)) * 0x846CA68B) & 0xFFFFFFFF
    x ^= x >> 16
    rank, family = divmod((block << 32) + x, len(_FAMILIES))
    name, build = _FAMILIES[family]
    return name, build(Random(seed), _Deck(rank, family))
