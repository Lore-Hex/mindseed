# SPDX-License-Identifier: Apache-2.0
"""Small causal worlds. Each narrator checks its trace against a second solution."""

import random
from itertools import combinations

type Record = tuple[str, str, str, str]

_NAMES = "Ada Nell Tom Rosa Kit Jo Vera Amir Mei Luis Bea Ravi Tess Mina Nico Leon Inez Finn Zola Hugo"
_COLORS = "red blue green silver gold yellow violet white pink orange black brown"
_PICTURES = "rose star moon kite pear boat leaf bell sun drum crown cloud heart wheel boot tree key"
_PLACES = "Willow Clover Copper Juniper Honey Pebble Apple Cedar Birch Robin Maple Moss Fern Primrose"


def _draw(r, words, n=2):
    return r.sample(words.split(), n)


def _mix(r, *parts):
    return " ".join(r.sample(parts, len(parts)))


def _place(r):
    return (
        r.choice(_PLACES.split())
        + " "
        + r.choice(["Hollow", "Bridge", "Bay", "Hill", "Park", "Point", "Green", "Cove", "Vale", "Springs"])
    )


def _article(word):
    return ("an " if word[0] in "aeiou" else "a ") + word


def _record(r, family, setup, question, first, change, follow, second, flip):
    a, why = first
    b, because = second
    assert (a != b) == flip
    assert a.isalpha() and b.isalpha()
    a, b = a.capitalize(), b.capitalize()
    text = f"{setup}\n\n{question} {a}. {why}\n\n{change} {follow} {b}. {because}"
    return family, text, a, b


# A signal picks one arm. Only the connection on that arm matters.
_ROUTES = [
    (
        "model railway",
        "mail train",
        "track",
        "station",
        "Harbor Mill Orchard Summit Market Quarry",
        "Tin roofs mark the little stations",
    ),
    (
        "toy canal",
        "paper barge",
        "channel",
        "dock",
        "Garden Wharf Terrace Meadow Island Village",
        "Painted reeds line the banks",
    ),
    (
        "marble run",
        "glass marble",
        "chute",
        "cup",
        "Dawn Noon Dusk Winter Spring Autumn",
        "Each collecting cup bears a name",
    ),
    (
        "puppet parade",
        "fox cart",
        "lane",
        "stage",
        "Pine Willow Hazel Maple Linden Chestnut",
        "Velvet curtains frame the stages",
    ),
    (
        "indoor kite show",
        "silk kite",
        "wire",
        "platform",
        "Thunder Rain Breeze Mist Snow Sunshine",
        "The platforms hang above the seats",
    ),
]


def _route(r, flip):
    pick = r.choice
    scene, item, arm, end, pool, detail = pick(_ROUTES)
    town = _place(r)
    who, other = _draw(r, _NAMES)
    colors = _draw(r, _COLORS)
    sides = _draw(r, "left right")
    stops = _draw(r, pool)
    signal = pick(colors)
    path = dict(zip(colors, sides))
    links = {s: pick(stops) for s in sides}
    touched = sides[colors.index(signal) ^ int(not flip)]
    old = links[touched]
    new = next(x for x in stops if x != old)
    flag = pick(("flag", "lamp", "pennant", "light", "beacon"))
    intro = pick(
        (
            f"In {who}'s imaginary town of {town}, the {scene} has a fork near the start.",
            f"{who} invented a {scene} for the storybook town of {town}. Its two {arm}s split just past the entrance.",
            f"The {scene} in fictional {town} is {who}'s design. A fork divides the {scene} into two {arm}s.",
        )
    )
    key = pick(
        (
            f"Under {who}'s rules, {colors[0]} sends the {item} down the {sides[0]} {arm}, while {colors[1]} sends it down the {sides[1]} one.",
            f"At the fork a {colors[1]} {flag} means take the {sides[1]} {arm}. With a {colors[0]} {flag}, the {item} takes the {sides[0]} {arm}.",
            f"{who} uses {colors[0]} for the {sides[0]} {arm} and {colors[1]} for the {sides[1]}. The {item} always follows that code.",
        )
    )
    ends = _mix(
        r,
        *(
            pick(
                (
                    f"The {s} {arm} leads to {links[s]}.",
                    f"{other} has connected the {s} {arm} to {links[s]}.",
                    f"At present the {s} {arm} feeds into {links[s]}.",
                )
            )
            for s in sides
        ),
    )
    setup = " ".join(
        (
            intro,
            f"{detail} at {stops[0]} and {stops[1]}.",
            pick(
                (
                    f"Each {arm} can be linked to either {end}. Even a shared destination at {pick(stops)} is possible.",
                    f"{other} sets each {arm} independently. Both can lead to one {end}, whether {stops[0]} or {stops[1]}.",
                )
            ),
            pick(
                (
                    f"Once past the fork, the {item} cannot cross to the other {arm}.",
                    f"After the fork the {item} follows its chosen {arm} all the way to the {end}.",
                )
            ),
            _mix(r, key, ends),
            pick(
                (
                    f"As the {item} sets off, {other} shows a {signal} {flag}.",
                    f"For this run {who} sets the {flag} to {signal} before releasing the {item}.",
                )
            ),
        )
    )
    question = pick(
        (
            f"Which {end} will the {item} reach?",
            f"Where will the {item} finish its trip?",
            f"What is the name of the final {end} for this {item}?",
        )
    )

    def trace(state, again):
        side = path[signal]
        answer = state[side]
        # Work back from each possible terminus to its accepted signals.
        assert [x for x in stops if signal in {c for c, s in path.items() if state[s] == x}] == [answer]
        if again:
            reason = pick(
                (
                    f"The {signal} {flag} still selects the {side} {arm}.",
                    f"{who}'s code still sends {signal} traffic to the {side}.",
                )
            )
            if touched == side:
                reason += pick(
                    (
                        f" Its new connection carries the {item} to {answer} instead of {old}.",
                        f" That is precisely the {arm} that now ends at {answer}.",
                    )
                )
            else:
                reason += pick(
                    (
                        f" Only the unused {touched} {arm} moved; the {side} one still reaches {answer}.",
                        f" The {item} never enters the {touched} {arm}, so it keeps its route to {answer}.",
                    )
                )
        else:
            reason = pick(
                (
                    f"The {flag} is {signal}, so the {item} takes the {side} {arm} at the fork. Following the {side} connection brings it to {answer}.",
                    f"First read {signal} in {who}'s code. That gives the {side} {arm}. Its exit, set separately by {other}, leads straight to {answer}.",
                    f"Only the {side} {arm} responds to {signal}. Once on that side, the {item} follows the link to {answer} without another choice.",
                )
            )
        return answer, reason

    change = pick(
        (
            f"Now {other} reconnects just the {touched} {arm}, moving its exit from {old} to {new}.",
            f"For another run, {who} makes one adjustment: the {touched} {arm} ends at {new} instead of {old}.",
            f"Keep the {signal} {flag} but switch the {touched} {arm} alone to {new}.",
        )
    )
    follow = pick(
        (
            f"Where does the {item} finish now?",
            f"Which {end} receives it this time?",
            f"What is the new run's final {end}?",
        )
    )
    return _record(
        r,
        "route",
        setup,
        question,
        trace(links, False),
        change,
        follow,
        trace(links | {touched: new}, True),
        flip,
    )


_VOTES = [
    ("picnic club", "fruit", "pack", "peaches pears apples grapes plums cherries", "basket"),
    ("garden circle", "flowers", "plant", "roses tulips lilies poppies daisies violets", "window box"),
    ("costume workshop", "fabric", "buy", "silk linen wool velvet cotton satin", "new cape"),
    ("music society", "instrument", "feature", "harp flute cello trumpet piano violin", "concert"),
    ("craft club", "material", "use", "clay wax paper cork felt wood", "model village"),
    ("dance troupe", "dance", "perform", "waltz polka jig tango samba foxtrot", "festival"),
]


def _vote(r, flip):
    pick = r.choice
    group, kind, verb, pool, project = pick(_VOTES)
    town = _place(r)
    names = _draw(r, _NAMES, 3)
    tokens = _draw(r, "shell bead coin button pebble feather acorn ribbon")
    options = _draw(r, pool)
    key = dict(zip(tokens, options))
    mover, left, right = names
    old, new = r.sample(tokens, 2)
    other = pick(tokens)
    votes = {mover: old, left: other, right: next(t for t in tokens if t != other) if flip else other}
    intro = pick(
        (
            f"In a story about {town}, three members of the {group} must choose what to {verb} for their {project}.",
            f"The {group} in imaginary {town} needs a choice of {kind} for its {project}. Three members have the deciding votes.",
            f"Imagine a {group} planning a {project} in {town}. Three friends get to decide what to {verb}.",
        )
    )
    rule = pick(
        (
            f"Each member of the {group} puts one token on a {pick(_COLORS.split())} tray. The {group} accepts whichever token appears at least twice.",
            f"By {town} custom each voter contributes one token. For the {project}, at least two matching tokens decide what to {verb}.",
            f"The {group} counts one token per person. For the {project}, the more popular token decides what to {verb}.",
        )
    )
    code = pick(
        (
            f"For the {project}, the {tokens[0]} stands for {options[0]} and the {tokens[1]} stands for {options[1]}.",
            f"This time they agree to use the {tokens[1]} for {options[1]} and the {tokens[0]} for {options[0]}.",
            f"The voting key lists {options[0]} beside the {tokens[0]} and {options[1]} beside the {tokens[1]}.",
        )
    )
    one, two, three = r.sample(names, 3)
    choices = pick(
        (
            f"The two options for the {project} are {options[0]} and {options[1]}. Each of the voters, {one}, {two} and {three}, can choose either option.",
            f"{one}, {two} and {three} have narrowed the choice to {options[1]} or {options[0]}. Each gets {_article(tokens[0])} and {_article(tokens[1])} to choose from.",
        )
    )
    ballot = _mix(
        r,
        *(
            pick(
                (
                    f"{n} votes with a single {t}.",
                    f"{n} puts down one {t}.",
                    f"The token from {n} is {'an' if t == 'acorn' else 'a'} {t}.",
                    f"{n} chooses the {t} for this vote.",
                )
            )
            for n, t in votes.items()
        ),
    )
    setup = " ".join((intro, choices, _mix(r, rule, code), ballot))
    question = pick(
        (
            f"What will the {group} {verb}?",
            f"Which {kind} wins the vote?",
            f"What do they decide to {verb} for the {project}?",
        )
    )

    def count(state):
        token = max(tokens, key=list(state.values()).count)
        supporters = [n for n in state if state[n] == token]
        answer = key[token]
        assert {key[x] for x, y in combinations(state.values(), 2) if x == y} == {answer}
        people = (
            f"all three of them, {one}, {two} and {three}"
            if len(supporters) == 3
            else " and ".join(r.sample(supporters, 2))
        )
        return answer, token, people

    a, winner, people = count(votes)
    b, after, backers = count(votes | {mover: new})
    why = pick(
        (
            f"The {winner} has support from {people}. That gives the {winner} more than half the votes. The {group} reads the key and finds {a} beside the {winner}.",
            f"Count the votes for the {winner}: they come from {people}. That meets the {group}'s two-vote minimum for {a} to win the choice of {kind}.",
            f"Look at the tokens from {people}. Each is a vote for the {winner}. With at least two votes, the {winner} wins, so they {verb} {a}.",
        )
    )
    change = pick(
        (
            f"Suppose {mover} alone reconsiders and trades the {old} for the {new} before the count.",
            f"Repeat the {project} vote with one change. {mover} puts down the {new} rather than the {old}.",
            f"Leave the votes of {left} and {right} in place, but give {mover} the {new} instead.",
        )
    )
    follow = pick(
        (
            f"What will they {verb} now?",
            f"Which {kind} wins this count?",
            f"What is the choice for the {project} this time?",
        )
    )
    if winner == after:
        reason = pick(
            (
                f"{left} and {right} already agree on the {after}. Their two votes secure {b} regardless of what {mover} contributes.",
                f"Even without counting {mover}, the {after} has two votes, from {right} and {left}. That is enough for {b}.",
            )
        )
    else:
        reason = pick(
            (
                f"{left} and {right} are split, so {mover} breaks the tie in favor of the {after}. Its entry is {b}.",
                f"The votes from {backers} now give the {after} a majority. The {old} has only one supporter left, so {b} wins.",
            )
        )
    return _record(r, "vote", setup, question, (a, why), change, follow, (b, reason), flip)


_PAIRS = [
    ("stamp press", "print", "picture", _PICTURES, "on the corner of a postcard"),
    ("music box", "play", "tune", "waltz lullaby march jig polka reel", "for a dancing doll"),
    (
        "puppet booth",
        "present",
        "character",
        "baker tailor sailor queen poet cook",
        "at the little window",
    ),
    ("toy dispenser", "release", "toy", "top ball train doll truck plane", "into a waiting basket"),
    ("cookie cutter", "make", "shape", "circle square star heart diamond oval", "in a sheet of dough"),
    (
        "ribbon loom",
        "weave",
        "pattern",
        "stripes dots checks waves diamonds flowers",
        "along a silk ribbon",
    ),
]


def _pair(r, flip):
    pick = r.choice
    machine, verb, noun, pool, where = pick(_PAIRS)
    town = _place(r)
    maker, user = _draw(r, _NAMES)
    slots = r.sample(pick((("upper", "lower"), ("left", "right"), ("front", "back"))), 2)
    changed, fixed = slots
    colors = _draw(r, _COLORS, 4)
    marks = _draw(r, "cross circle square triangle spiral dot dash star")
    groups = dict(zip(marks, (colors[:2], colors[2:])))
    mark = {c: m for m, pair in groups.items() for c in pair}
    same, different = _draw(r, pool)
    old = pick(colors)
    new = pick([c for c in colors if c != old and (mark[c] != mark[old]) == flip])
    cards = {changed: old, fixed: pick(colors)}
    intro = pick(
        (
            f"For the make-believe fair in {town}, {maker} has built a {machine}. With two colored cards, {user} can choose what to {verb} {where}.",
            f"In a tale set in {town}, {user} tries out a {machine} made by {maker}. A pair of cards tells it what to {verb} {where}.",
            f"Imagine {maker}'s new {machine} at the {town} fair. With two colored cards, {user} can choose what it will {verb} {where}.",
        )
    )
    mechanism = pick(
        (
            f"Each slot of the {machine} reads color as a mark. Both follow {maker}'s key, and {user} may use duplicate cards.",
            f"Behind each slot, {maker} fitted a reader that converts color to a mark. {user} can feed the {machine} two cards of one color.",
            f"{maker} gave both slots identical readers. Each {machine} reader uses {maker}'s color key to find a mark. {user} may repeat a color.",
        )
    )
    lookup = _mix(
        r,
        *(
            pick(
                (
                    f"Both {x} and {y} count as a {m}.",
                    f"The reader gives a {m} for either {y} or {x}.",
                    f"A {m} is the mark for {x} and for {y}.",
                )
            )
            for m, (x, y) in groups.items()
        ),
    )

    def the(value):
        return value if noun == "pattern" else _article(value)

    comparison = pick(
        (
            f"Matching marks tell the {machine} to {verb} {the(same)}; unlike marks tell it to {verb} {the(different)}.",
            f"{maker} chose {the(different)} for two different marks and {the(same)} for two identical marks.",
            f"For matching marks, {maker} set the {machine} to {verb} {the(same)}. Otherwise it will {verb} {the(different)}.",
        )
    )
    x, y = r.sample(slots, 2)
    load = pick(
        (
            f"{user} puts {cards[x]} in the {x} slot and {cards[y]} in the {y} slot.",
            f"The {x} reader gets {_article(cards[x])} card. {user} feeds {_article(cards[y])} card to the {y} reader.",
            f"For the first try, {user} chooses {cards[y]} for the {y} slot and {cards[x]} for the {x}.",
        )
    )
    setup = " ".join((intro, mechanism, _mix(r, lookup, comparison), load))
    question = pick(
        (
            f"What will the {machine} {verb}?",
            f"Which {noun} does {user} get?",
            f"What does {user}'s pair of cards select?",
        )
    )

    def read(state):
        a, b = (mark[state[s]] for s in (x, y))
        answer = same if a == b else different
        # Membership in a single color group, without translating the cards.
        assert answer == (
            same if any(set(state.values()) <= set(g) for g in groups.values()) else different
        )
        return answer, "a match" if a == b else "a mismatch"

    a, result = read(cards)
    b, revised = read(cards | {changed: new})
    why = pick(
        (
            f"The {x} reader turns {cards[x]} into a {mark[cards[x]]}, while the {y} reader turns {cards[y]} into a {mark[cards[y]]}. That gives {result}, which selects {a}.",
            f"Read the cards in {x} then {y} order. From {cards[x]} we get a {mark[cards[x]]}; from {cards[y]} we get a {mark[cards[y]]}. The rule for {result} gives {a}.",
            f"Looking up {cards[y]} for the {y} slot gives a {mark[cards[y]]}. The {x} slot reads {cards[x]} as a {mark[cards[x]]}. So {user} gets {a} for {result}.",
        )
    )
    change = pick(
        (
            f"Now {user} exchanges only the {changed} card, replacing {old} with {new}.",
            f"For a second try, {user} leaves the {fixed} slot alone but loads {new} into the {changed} slot.",
            f"Change the card in the {changed} slot from {old} to {new}. Keep {cards[fixed]} in the {fixed} slot.",
        )
    )
    follow = pick(
        (
            f"Which {noun} comes up now?",
            f"What will it {verb} this time?",
            f"What does the {machine} select for {user} now?",
        )
    )
    if mark[old] == mark[new]:
        why2 = pick(
            (
                f"{new.capitalize()} and {old} both give a {mark[old]}. Against the {fixed} slot's {mark[cards[fixed]]}, that still produces {revised}, so {b} remains the choice.",
                f"The {changed} reader treats {new} just like {old}: both mean a {mark[new]}. Neither mark has moved, so {revised} still gives {b}.",
            )
        )
    else:
        why2 = pick(
            (
                f"The {changed} mark goes from a {mark[old]} to a {mark[new]}. The {fixed} mark stays a {mark[cards[fixed]]}, making this {revised} and selecting {b}.",
                f"{new.capitalize()} gives a {mark[new]} instead of a {mark[old]}. Paired with the {mark[cards[fixed]]} from {cards[fixed]}, it gives {revised}, the setting for {b}.",
            )
        )
    return _record(r, "pair", setup, question, (a, why), change, follow, (b, why2), flip)


# Fully opaque layers with independently selected pictures.
_LAYERS = [
    ("puppet theater", "backdrop", "curtain", "audience", "stage"),
    ("lantern shop", "window display", "screen", "passersby", "shop window"),
    ("picture book", "cover", "flap", "readers", "front cover"),
    ("parade float", "side panel", "banner", "spectators", "side of the float"),
    ("toy museum", "display case", "panel", "visitors", "glass case"),
]


def _layer(r, flip):
    pick = r.choice
    scene, display, layer, viewers, surface = pick(_LAYERS)
    town = _place(r)
    owner, artist = _draw(r, _NAMES)
    fabrics = _draw(r, "cotton silk linen satin velvet canvas")
    pictures = _draw(r, _PICTURES, 4)
    codes = {s: dict(zip(("day", "night"), pictures[i * 2 : i * 2 + 2])) for i, s in enumerate(fabrics)}
    settings = {s: pick(("day", "night")) for s in fabrics}
    front, back = r.sample(fabrics, 2)
    target = front if flip else back
    old = settings[target]
    new = "night" if old == "day" else "day"
    intro = pick(
        (
            f"In a story set in {town}, {owner} commissions a special {display} for a {scene}. {artist} makes two reversible {layer}s to fit the {surface}.",
            f"Imagine a {scene} in {town} with a rather unusual {display}. {artist} designs a pair of two-sided {layer}s for {owner}.",
            f"For a fictional {scene} in {town}, {owner} wants a {display} that can change pictures. {artist} supplies two cloth {layer}s for the {surface}.",
        )
    )
    rules = pick(
        (
            f"Each {layer} fills the entire {surface} and is opaque. When {owner} stacks them, {viewers} see the outward face of the nearer {layer} alone.",
            f"Both {layer}s cover the whole {surface}. Neither {fabrics[0]} nor {fabrics[1]} is transparent. The {viewers} see just the front {layer}'s outward picture.",
            f"Each {layer} completely hides the {surface} behind it. From the front, {viewers} see only the closest {layer} and its outward picture.",
        )
    )
    design = _mix(
        r,
        *(
            pick(
                (
                    f"The {s} {layer} shows a {d['day']} on its day side and a {d['night']} on its night side.",
                    f"On {s}, {artist} paints a {d['night']} for night and a {d['day']} for day.",
                    f"For the {s} {layer}, the day picture is a {d['day']} and the night picture a {d['night']}.",
                )
            )
            for s, d in codes.items()
        ),
    )
    position = pick(
        (
            f"{owner} places the {front} {layer} in front of the {back} one.",
            f"The {back} {layer} sits behind the {front} one on the {surface}.",
            f"Between the {back} {layer} and the {viewers}, {owner} puts the {front} {layer}.",
        )
    )
    x, y = r.sample(fabrics, 2)
    faces = pick(
        (
            f"The sides facing out are {settings[x]} for {x} and {settings[y]} for {y}.",
            f"{owner} turns the {settings[x]} face of the {x} {layer} and the {settings[y]} face of the {y} one outward.",
        )
    )
    setup = " ".join((intro, _mix(r, rules, design), _mix(r, position, faces)))
    question = pick(
        (
            f"Which picture can the {viewers} see?",
            f"What image is visible on the {display}?",
            f"Which picture faces the {viewers} on the finished {display}?",
        )
    )

    def visible(state):
        answer = codes[front][state[front]]
        # Lay the images down from far to near, covering the previous image.
        canvas = None
        for s in (back, front):
            canvas = pictures[2 * fabrics.index(s) + int(state[s] == "night")]
        assert canvas == answer
        return answer

    a = visible(settings)
    b = visible(settings | {target: new})
    why = pick(
        (
            f"The {front} {layer} blocks the {back} one. Its {settings[front]} side faces out, and {artist} put the {a} on that face.",
            f"The {viewers} look first at {front}, not {back}. The {settings[front]} picture on {front} is the {a}, so that is all they see.",
            f"Although the {back} {layer} faces out with a {codes[back][settings[back]]}, it sits behind {front}. The exposed {settings[front]} face of {front} shows the {a}.",
        )
    )
    change = pick(
        (
            f"Now {owner} turns only the {target} {layer} over to its {new} side, keeping {front} in front.",
            f"Keeping the {front} {layer} in front, {artist} changes just the {target} face from {old} to {new}.",
            f"Suppose the {target} {layer} alone faces {new} side out instead. Keep both {layer}s in their original positions.",
        )
    )
    follow = pick(
        (
            "Which picture is visible now?",
            f"What can the {viewers} see this time?",
            f"What image appears on the {display} now?",
        )
    )
    if target == front:
        reason = pick(
            (
                f"The {front} {layer} is still closest. Its {new} picture, the {b}, replaces the {a} in full view of the {viewers}.",
                f"Turning the front {layer} exposes the {b} on its {new} side. The {back} {layer} is still hidden.",
            )
        )
    else:
        reason = pick(
            (
                f"The {codes[back][new]} now faces outward on {back}, but {front} covers it. The {a} on the {settings[front]} side stays in view.",
                f"Only the hidden {back} picture changes. The {front} {layer} still shows its {settings[front]} face, which bears the {b}.",
            )
        )
    return _record(r, "layer", setup, question, (a, why), change, follow, (b, reason), flip)


_STALLS = [
    ("street market", "stall", "fruit", "pears grapes figs apples oranges peaches", "picnic"),
    ("flower show", "booth", "flowers", "roses daisies lilies tulips carnations poppies", "bouquet"),
    ("art fair", "stand", "paint", "ochre scarlet indigo turquoise crimson lavender", "mural"),
    ("weaving festival", "tent", "fiber", "flax wool cotton silk hemp bamboo", "scarf"),
    ("village bakery fair", "cart", "bread", "rye sourdough brioche focaccia baguette pita", "lunch"),
    ("winter bazaar", "counter", "spice", "ginger cinnamon cloves nutmeg cardamom vanilla", "cake"),
]


def _first(r, flip):
    pick = r.choice
    fair, site, product, pool, purpose = pick(_STALLS)
    town = _place(r)
    buyer, *sellers = _draw(r, _NAMES, 4)
    stock = dict(zip(sellers, _draw(r, pool, 3)))
    order = r.sample(sellers, 3)
    # Keep a fallback seller available, even when the edited shop closes.
    target = order[pick((0, 1) if flip else (1, 2))]
    others = [n for n in order if n != target]
    opened = {n: pick((True, False)) for n in sellers}
    if flip:
        if target == order[1]:
            opened[order[0]] = False
        if not opened[others[0]]:
            opened[others[1]] = True
    elif not any(opened[n] for n in order[: order.index(target)]):
        opened[pick(order[: order.index(target)])] = True
    intro = pick(
        (
            f"In a story about the {town} {fair}, {buyer} needs some {product} for a {purpose}. Three sellers join {buyer} in a local shopping game.",
            f"Imagine {_article(fair)} in {town}. In search of {product} for a {purpose}, {buyer} joins a game involving three {site}s.",
            f"At the make-believe {town} {fair}, {buyer} is looking for {product} for a {purpose}. The fair has a special rule for choosing a {site}.",
        )
    )
    rule = pick(
        (
            f"{buyer} must follow a drawn route, skipping closed {site}s. At the first open {site}, {buyer} buys the only kind of {product} offered there.",
            f"Each {site} offers one kind of {product}. On the assigned walk, {buyer} passes any closed {site} but buys {product} at the first open one.",
            f"Each {site} has just one option. {buyer} checks the {site}s in order and takes the {product} at the first open {site}.",
        )
    )
    x, y, z = order
    walk = pick(
        (
            f"The route card sends {buyer} to {x} first, then {y}, then {z}.",
            f"{buyer} draws a path starting at {x}, continuing to {y} and ending at {z}.",
            f"Today's order puts {x} at the start and {z} at the finish, with {y} between them.",
        )
    )
    facts = _mix(
        r,
        *(
            pick(
                (
                    f"{n} sells {stock[n]} and is {'open' if opened[n] else 'closed'} today.",
                    f"The {site} run by {n} offers {stock[n]}. It is {'open' if opened[n] else 'closed'}.",
                    f"{n}'s {site}, the one with {stock[n]}, is {'open' if opened[n] else 'closed'}.",
                )
            )
            for n in sellers
        ),
    )
    limit = pick(
        (
            f"Once {buyer} has bought {product}, the walk ends. No second {site} can supply the {purpose}.",
            f"Even if {buyer} prefers another kind of {product}, the first open {site} gets the sale.",
        )
    )
    setup = " ".join((intro, rule, limit, _mix(r, walk, facts)))
    question = pick(
        (
            f"What does {buyer} buy?",
            f"Which {product} does {buyer} take home?",
            f"What does {buyer} end up with for the {purpose}?",
        )
    )

    def shop(state):
        chosen = next(n for n in order if state[n])
        assert chosen == min((n for n in sellers if state[n]), key=order.index)
        skipped = order[: order.index(chosen)]
        if skipped:
            missed = " and ".join(skipped)
            start = pick(
                (
                    f"{buyer} passes {missed} because of the closed {site}{'s' if len(skipped) > 1 else ''}.",
                    f"With {missed} closed, {buyer} has to keep walking.",
                )
            )
        else:
            start = pick(
                (
                    f"The walk starts at {chosen}, whose {site} is already open.",
                    f"Right at the start, {buyer} finds {chosen} open for business.",
                )
            )
        return chosen, start

    before, start = shop(opened)
    after, revised = shop(opened | {target: not opened[target]})
    a, b = stock[before], stock[after]
    why = (
        start
        + " "
        + pick(
            (
                f"That makes {before} the first available seller. At that {site}, {buyer} can only buy {a}.",
                f"The first available {site} belongs to {before}, so {buyer} must take the {a} sold there.",
                f"The shopping rule settles the purchase at {before}'s {site}. Since {before} sells only {a}, that decides the {product}.",
            )
        )
    )
    action = "closes" if opened[target] else "opens"
    change = pick(
        (
            f"Now suppose only {target} {action} before {buyer} sets out. Keep the same walking order.",
            f"On another visit, {target} {action} the {site}. Only that {site} changes; {buyer} follows the same path.",
            f"Change just one fact about the {fair}: {target}'s {site} is {'closed' if opened[target] else 'open'} when {buyer} starts.",
        )
    )
    follow = pick(
        (
            f"What does {buyer} buy this time?",
            f"Which {product} goes home with {buyer} now?",
            f"What does {buyer} get for the {purpose} now?",
        )
    )
    if before == after:
        reason = pick(
            (
                f"{before} is still open and comes before {target}. By the time {target}'s {site} could matter, {buyer} has already bought {b}.",
                f"The walk still ends at {before}'s open {site} with a purchase of {b}. The stop at {target} falls later on the route.",
            )
        )
    else:
        reason = (
            revised
            + " "
            + pick(
                (
                    f"Now {after} is the earliest open seller, putting {b} in {buyer}'s bag.",
                    f"The first open {site} is now the one selling {b}, run by {after}.",
                )
            )
        )
    return _record(r, "first", setup, question, (a, why), change, follow, (b, reason), flip)


_FAMILIES = (_route, _vote, _pair, _layer, _first)


def generate(rng: random.Random, index: int, flip: bool) -> tuple[str, str, str, str]:
    """Draw a standalone scenario using only the caller's random stream."""
    return rng.choice(_FAMILIES)(rng, flip)
