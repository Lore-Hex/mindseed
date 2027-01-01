# SPDX-License-Identifier: Apache-2.0
# Generated with Neon for the Relay pretraining experiment.
"""Synthetic 2-hop bridge-selection curriculum (Apache-2.0, stdlib only)."""

from __future__ import annotations

import random
from collections.abc import Iterator

STEMS = [
    "Alder",
    "Amber",
    "Ash",
    "Barrow",
    "Birch",
    "Bramble",
    "Brook",
    "Cedar",
    "Clover",
    "Cobalt",
    "Copper",
    "Cypress",
    "Fern",
    "Flint",
    "Granite",
    "Hazel",
    "Heath",
    "Juniper",
    "Kestrel",
    "Lark",
    "Linden",
    "Maple",
    "Marigold",
    "Ochre",
    "Osprey",
    "Pine",
    "Redwood",
    "Rowan",
    "Slate",
    "Willow",
]
MODS = [
    "Blue",
    "Bright",
    "Clear",
    "East",
    "Golden",
    "Green",
    "High",
    "Iron",
    "Long",
    "North",
    "Old",
    "Red",
    "Silver",
    "South",
    "West",
    "White",
]
FIRST = [
    "Amina",
    "Bram",
    "Caleb",
    "Celine",
    "Dario",
    "Elena",
    "Farid",
    "Freya",
    "Gavin",
    "Greta",
    "Hana",
    "Idris",
    "Jules",
    "Keiko",
    "Linnea",
    "Lukas",
    "Maren",
    "Nadia",
    "Nora",
    "Owen",
    "Priya",
    "Quinn",
    "Rafael",
    "Samir",
    "Sonia",
    "Tessa",
    "Tomas",
    "Uma",
    "Viktor",
    "Wren",
    "Yael",
    "Zara",
]
LAST = [
    "Alder",
    "Ash",
    "Bellini",
    "Birch",
    "Brook",
    "Cho",
    "Delgado",
    "Flint",
    "Gallagher",
    "Haddad",
    "Halvorsen",
    "Heath",
    "Kowalski",
    "Linden",
    "Lindholm",
    "Mercer",
    "Moreau",
    "Nair",
    "Novak",
    "Okafor",
    "Petrov",
    "Rowan",
    "Sato",
    "Slate",
    "Solberg",
    "Sorensen",
    "Stone",
    "Tanabe",
    "Vargas",
    "Vermeer",
    "Volkov",
    "Whitaker",
    "Yilmaz",
    "Zimmer",
]
SUF = {
    "place": [
        "Bay",
        "Bend",
        "Bluff",
        "Cove",
        "Creek",
        "Crossing",
        "Falls",
        "Flats",
        "Ford",
        "Harbor",
        "Hollow",
        "Landing",
        "Meadow",
        "Mesa",
        "Pass",
        "Pier",
        "Point",
        "Ridge",
        "Springs",
        "Valley",
    ],
    "firm": [
        "Associates",
        "Collective",
        "Foundry",
        "Group",
        "Guild",
        "Holdings",
        "Line",
        "Marine",
        "Partners",
        "Shipping",
        "Syndicate",
        "Timber",
        "Trading",
        "Trust",
        "Union",
        "Works",
    ],
    "press": [
        "Books",
        "Editions",
        "Folio",
        "House",
        "Imprint",
        "Ink",
        "Media",
        "Paper",
        "Press",
        "Print",
        "Publishing",
        "Studio",
    ],
    "work": [
        "Almanac",
        "Atlas",
        "Chronicle",
        "Digest",
        "Dispatch",
        "Gazette",
        "Guide",
        "Herald",
        "Monitor",
        "Observer",
        "Post",
        "Quarterly",
        "Reader",
        "Review",
        "Weekly",
        "Yearbook",
    ],
    "vessel": [
        "Barge",
        "Clipper",
        "Cutter",
        "Dory",
        "Express",
        "Ferry",
        "Launch",
        "Liner",
        "Packet",
        "Schooner",
        "Skiff",
        "Sloop",
        "Steamer",
        "Tender",
        "Tug",
        "Yawl",
    ],
    "event": [
        "Carnival",
        "Chorus",
        "Classic",
        "Concert",
        "Congress",
        "Derby",
        "Fair",
        "Festival",
        "Forum",
        "Gala",
        "Jubilee",
        "Pageant",
        "Parade",
        "Recital",
        "Regatta",
        "Showcase",
    ],
}
PREFIX = STEMS + MODS
STEM_S, MOD_S, FIRST_S, LAST_S = set(STEMS), set(MODS), set(FIRST), set(LAST)
HEADS = ("Bulletin", "Roster", "Notice", "Record", "Brief", "Filing")
SENDERS = (
    "Operations Desk",
    "District Office",
    "Planning Clerk",
    "Harbor Office",
    "Editorial Desk",
    "Field Coordinator",
)
PERIODS = ("Q1", "Q2", "Q3", "Q4", "Spring", "Autumn", "Midyear", "Annual")

DOMAINS = (
    (
        "Newsroom",
        "Assignments remain active through the current term.",
        ("person", "person", "person"),
        (
            "{a} succeeded {b} as desk chief.",
            "{b} was succeeded as desk chief by {a}.",
            "Desk chief {a} (predecessor: {b}).",
            "Outgoing desk chief {b}; incoming: {a}.",
        ),
        (
            "{a} coached {b} on live coverage.",
            "{b} was coached on live coverage by {a}.",
            "Live-coverage coach {a} -> trainee {b}.",
            "Trainee {b} (live-coverage coach: {a}).",
        ),
        (
            "{a} appointed {b} as evening anchor.",
            "{b} was appointed evening anchor by {a}.",
            "Desk chief {a} | evening anchor: {b}.",
            "Evening anchor {b} (appointed by {a}).",
        ),
        (
            "{a} named {b} as copy editor.",
            "{b} was named copy editor by {a}.",
            "Desk chief {a} | copy editor: {b}.",
            "Copy editor {b} (named by {a}).",
        ),
        (
            "Who was appointed evening anchor by the desk chief whom {a} succeeded?",
            "Which evening anchor was appointed by the predecessor of {a} as desk chief?",
            "Who did the outgoing desk chief replaced by {a} appoint as evening anchor?",
        ),
        (
            "Who succeeded the desk chief who appointed {a} as evening anchor?",
            "Which desk chief replaced the official who appointed {a} as evening anchor?",
            "Who took over as desk chief from the person who appointed {a} as evening anchor?",
        ),
    ),
    (
        "Transit",
        "Timetables are reviewed at the start of each season.",
        ("place", "place", "place"),
        (
            "The night rail runs from {a} to {b}.",
            "{b} receives the night rail from {a}.",
            "Night rail: {a} -> {b}.",
            "Night rail terminus {b} (origin: {a}).",
        ),
        (
            "The mail coach runs from {a} to {b}.",
            "{b} receives the mail coach from {a}.",
            "Mail coach: {a} -> {b}.",
            "Mail coach terminus {b} (origin: {a}).",
        ),
        (
            "The coastal tram departs {a} for {b}.",
            "{b} is reached by coastal tram from {a}.",
            "Coastal tram: {a} -> {b}.",
            "Coastal tram arrival {b} (from {a}).",
        ),
        (
            "The timber ferry departs {a} for {b}.",
            "{b} is reached by timber ferry from {a}.",
            "Timber ferry: {a} -> {b}.",
            "Timber ferry arrival {b} (from {a}).",
        ),
        (
            "Where does the coastal tram go from the terminus of the night rail out of {a}?",
            "Which stop is reached by coastal tram from where the night rail from {a} ends?",
            "What stop does the coastal tram reach from the night rail terminus for {a}?",
        ),
        (
            "Where does the night rail start for the hub sending the coastal tram to {a}?",
            "Which town sends the night rail to the coastal tram departure point for {a}?",
            "What is the origin of the night rail ending at the hub with coastal tram service to {a}?",
        ),
    ),
    (
        "Supply",
        "Service agreements renew automatically unless amended.",
        ("firm", "firm", "firm"),
        (
            "{a} supplies milled timber to {b}.",
            "{b} sources milled timber from {a}.",
            "Milled timber supplier {a} -> buyer {b}.",
            "Buyer {b} (milled timber supplier: {a}).",
        ),
        (
            "{a} leases cold storage to {b}.",
            "{b} rents cold storage from {a}.",
            "Cold storage lessor {a} -> tenant {b}.",
            "Tenant {b} (cold storage lessor: {a}).",
        ),
        (
            "{a} retains {b} for customs brokerage.",
            "{b} handles customs brokerage for {a}.",
            "Client {a} | customs broker: {b}.",
            "Customs broker {b} (client: {a}).",
        ),
        (
            "{a} retains {b} for fleet insurance.",
            "{b} provides fleet insurance for {a}.",
            "Client {a} | fleet insurer: {b}.",
            "Fleet insurer {b} (client: {a}).",
        ),
        (
            "Which firm handles customs brokerage for the buyer of milled timber from {a}?",
            "Who is the customs broker for the company sourcing milled timber from {a}?",
            "Which customs broker serves the firm supplied with milled timber by {a}?",
        ),
        (
            "Which firm supplies milled timber to the client using {a} for customs brokerage?",
            "Who sells milled timber to the company whose customs broker is {a}?",
            "Which milled timber supplier serves the client represented by {a} in customs brokerage?",
        ),
    ),
    (
        "Publishing",
        "Catalog entries reflect the latest press filings.",
        ("work", "press", "place"),
        (
            "{a} is published by {b}.",
            "{b} publishes {a}.",
            "Title: {a} | publisher: {b}.",
            "Publisher {b} - title: {a}.",
        ),
        (
            "{a} is typeset by {b}.",
            "{b} typesets {a}.",
            "Title: {a} | typesetter: {b}.",
            "Typesetter {b} - title: {a}.",
        ),
        (
            "{a} keeps its editorial desk in {b}.",
            "{b} hosts the editorial desk of {a}.",
            "{a} | editorial desk: {b}.",
            "Editorial desk in {b} ({a}).",
        ),
        (
            "{a} operates its bindery in {b}.",
            "{b} hosts the bindery of {a}.",
            "{a} | bindery: {b}.",
            "Bindery in {b} ({a}).",
        ),
        (
            "Where is the editorial desk of the publisher of {a}?",
            "Which town hosts the editorial desk of the press publishing {a}?",
            "In what town does the publisher of {a} keep its editorial desk?",
        ),
        (
            "Which title is published by the press with its editorial desk in {a}?",
            "What publication does the press keeping its editorial desk in {a} publish?",
            "Which work is issued by the publisher whose editorial desk is in {a}?",
        ),
    ),
    (
        "Harbor",
        "Vessel and board postings are logged each month.",
        ("vessel", "person", "firm"),
        (
            "{a} is captained by {b}.",
            "{b} captains {a}.",
            "Vessel {a} | captain: {b}.",
            "Captain {b} - vessel: {a}.",
        ),
        (
            "{a} is inspected by {b}.",
            "{b} inspects {a}.",
            "Vessel {a} | inspector: {b}.",
            "Inspector {b} - vessel: {a}.",
        ),
        (
            "{a} chairs the safety board of {b}.",
            "The safety board of {b} is chaired by {a}.",
            "Safety board chair {a} | body: {b}.",
            "Organization {b} (safety board chair: {a}).",
        ),
        (
            "{a} audits the crew roster of {b}.",
            "The crew roster of {b} is audited by {a}.",
            "Roster auditor {a} | body: {b}.",
            "Organization {b} (roster auditor: {a}).",
        ),
        (
            "Which group has the captain of {a} as its safety board chair?",
            "What organization has its safety board chaired by the captain of {a}?",
            "Which body relies on the captain of {a} to chair its safety board?",
        ),
        (
            "Which vessel is captained by the safety board chair of {a}?",
            "What vessel does the chair of the safety board of {a} captain?",
            "Which craft has the safety board chair of {a} as captain?",
        ),
    ),
    (
        "Civic",
        "Local notices are filed two weeks before opening day.",
        ("event", "place", "person"),
        (
            "{a} opens in {b}.",
            "{b} hosts the opening of {a}.",
            "Event {a} | opening town: {b}.",
            "Opening host {b} - event: {a}.",
        ),
        (
            "{a} closes in {b}.",
            "{b} hosts the closing of {a}.",
            "Event {a} | closing town: {b}.",
            "Closing host {b} - event: {a}.",
        ),
        (
            "{a} appointed {b} as town clerk.",
            "{b} serves as town clerk of {a}.",
            "Town {a} | town clerk: {b}.",
            "Town clerk {b} ({a}).",
        ),
        (
            "{a} appointed {b} as fire marshal.",
            "{b} serves as fire marshal of {a}.",
            "Town {a} | fire marshal: {b}.",
            "Fire marshal {b} ({a}).",
        ),
        (
            "Who serves as town clerk of the town where {a} opens?",
            "Who is the town clerk in the opening town of {a}?",
            "Which person was appointed town clerk where {a} holds its opening?",
        ),
        (
            "Which event opens in the town where {a} serves as town clerk?",
            "What gathering holds its opening in the town that appointed {a} as town clerk?",
            "Which event has its opening hosted by the town served by town clerk {a}?",
        ),
    ),
)


def _fresh(rng: random.Random, kind: str) -> str:
    if kind == "person":
        return f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    sufs = SUF[kind]
    if rng.random() < 0.4:
        return f"{rng.choice(MODS)} {rng.choice(STEMS)} {rng.choice(sufs)}"
    return f"{rng.choice(PREFIX)} {rng.choice(sufs)}"


def _shared(rng: random.Random, kind: str, share: str) -> str:
    toks = share.split()
    if kind == "person":
        if toks[0] in FIRST_S and toks[-1] in LAST_S:
            return (
                f"{toks[0]} {rng.choice(LAST)}"
                if rng.randrange(2)
                else f"{rng.choice(FIRST)} {toks[-1]}"
            )
        hits = [t for t in toks if t in LAST_S]
        return f"{rng.choice(FIRST)} {rng.choice(hits)}" if hits else _fresh(rng, kind)
    sufs = SUF[kind]
    st, md, sf = (
        [t for t in toks if t in STEM_S],
        [t for t in toks if t in MOD_S],
        [t for t in toks if t in sufs],
    )
    if len(toks) == 3 and md and st and sf:
        slot, parts = rng.randrange(3), list(toks)
        parts[slot] = rng.choice((MODS, STEMS, sufs)[slot])
        return " ".join(parts)
    long = rng.random() < 0.4
    if st and (not sf or rng.random() < 0.65):
        return (f"{rng.choice(MODS)} " if long else "") + f"{rng.choice(st)} {rng.choice(sufs)}"
    if md and (not sf or rng.randrange(2)):
        return f"{rng.choice(md)} " + (f"{rng.choice(STEMS)} " if long else "") + rng.choice(sufs)
    if sf:
        return (
            f"{rng.choice(MODS)} {rng.choice(STEMS)}" if long else rng.choice(PREFIX)
        ) + f" {rng.choice(sf)}"
    return _fresh(rng, kind)


def _entity(rng: random.Random, kind: str, used: set[str], share: str | None = None) -> str:
    for i in range(60):
        cand = _shared(rng, kind, share) if share and i < 30 else _fresh(rng, kind)
        lo = cand.lower()
        if lo not in used and all(lo not in u and u not in lo for u in used):
            used.add(lo)
            return cand
    raise RuntimeError("exhausted entity space")


def _render(rng: random.Random, topic: str, tail: str, lines: list[str], rec: bool) -> str:
    period, head, cut = rng.choice(PERIODS), f"{topic} {rng.choice(HEADS)}", len(lines) // 2
    s = rng.choice((2, 3, 4)) if rec else rng.choice((0, 1, 2, 3, 5))
    return (
        f"{head} -- {' '.join(lines)} {tail}",
        f"Subject: {head}\nFrom: {rng.choice(SENDERS)}\n{' '.join(lines[:cut])}\n{' '.join(lines[cut:])}",
        f"{topic} Summary:\n" + "\n".join(f"- {x}" for x in lines),
        f"{topic} Notes ({period}):\n" + "\n".join(f"{i}. {x}" for i, x in enumerate(lines, 1)),
        f"[{head} | {period}]\n" + "\n".join(lines) + f"\nNote: {tail}",
        f"{topic} Update ({period}): {' '.join(lines)}",
    )[s]


def _hop_doc(
    rng: random.Random,
    topic: str,
    tail: str,
    rel: tuple[str, ...],
    alt: tuple[str, ...],
    key: str,
    val: str,
    key_t: str,
    val_t: str,
    key_left: bool,
    used: set[str],
) -> str:
    def pair(k, v):
        return (k, v) if key_left else (v, k)

    key_look = _entity(rng, key_t, used, key if rng.random() < 0.85 else None)
    val_look = _entity(rng, val_t, used, val if rng.random() < 0.45 else None)
    facts = [(rel, *pair(key, val)), (rel, *pair(key_look, val_look))]
    mode = rng.random()
    if mode < 0.80:
        facts.append(
            (alt, *pair(key, _entity(rng, val_t, used, val if rng.random() < 0.70 else None)))
        )
    if not 0.70 <= mode < 0.80:
        facts.append(
            (
                alt,
                *pair(
                    key_look, _entity(rng, val_t, used, val_look if rng.random() < 0.45 else None)
                ),
            )
        )
    rng.shuffle(facts)
    rec = rng.random() < 0.35
    lines = [r[(2 if rec else 0) + rng.randrange(2)].format(a=a, b=b) for r, a, b in facts]
    return _render(rng, topic, tail, lines, rec)


def lessons(rng: random.Random) -> Iterator[tuple[str, str, str, str, str, str]]:
    """Yield (question, first_hit, second_hit, anchor, bridge, answer) tuples."""
    while True:
        topic, tail, (t0, t1, t2), r1, r1a, r2, r2a, qf, qr = rng.choice(DOMAINS)
        fwd = bool(rng.randrange(2))
        used: set[str] = set()
        ta, tb, tc = (t0, t1, t2) if fwd else (t2, t1, t0)
        anchor = _entity(rng, ta, used)
        bridge = _entity(rng, tb, used, anchor if rng.random() < 0.55 else None)
        answer = _entity(rng, tc, used, bridge if rng.random() < 0.35 else None)
        q = rng.choice(qf if fwd else qr).format(a=anchor)
        h1, h2 = ((r1, r1a), (r2, r2a)) if fwd else ((r2, r2a), (r1, r1a))
        d1 = _hop_doc(rng, topic, tail, *h1, anchor, bridge, ta, tb, fwd, used)
        d2 = _hop_doc(rng, topic, tail, *h2, bridge, answer, tb, tc, fwd, used)
        ql, d1l, d2l = q.lower(), d1.lower(), d2.lower()
        if (
            anchor in q
            and anchor in d1
            and anchor.lower() not in d2l
            and bridge in d1
            and bridge in d2
            and bridge.lower() not in ql
            and answer in d2
            and answer.lower() not in d1l
            and answer.lower() not in ql
        ):
            yield q, d1, d2, anchor, bridge, answer
