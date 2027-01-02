# SPDX-License-Identifier: Apache-2.0
"""Paired, one-word changes to everyday reading situations."""

from itertools import combinations, permutations, product
from random import Random

SEED = 162943827501


def _versions(text):
    """Expand one [left|right] contrast, preserving all surrounding prose."""
    start, rest = text.split("[")
    choices, end = rest.split("]")
    left, right = choices.split("|")
    return start + left + end, start + right + end


def _draw_pairs(rng, nouns):
    # Use each unordered pair once in this setting, with two unused alternatives.
    pool = nouns.split()
    pairs = list(combinations(pool, 2))
    rng.shuffle(pairs)
    for pair in pairs:
        first, second = rng.sample(pair, 2)
        others = rng.sample([word for word in pool if word not in pair], 2)
        yield (first, second, *others)


_NAMES = (
    "Jess",
    "Ben",
    "Rosa",
    "Kim",
    "Jay",
    "Nina",
    "Will",
    "Grace",
    "Sam",
    "Lily",
    "Max",
    "Gail",
    "Tom",
    "Alice",
    "Leo",
    "Kate",
)


# Each invitation has an original venue and a replacement. The second part
# determines which version of the directions the visitor actually uses.
_PLANS = (
    (
        "gate fountain bridge pond statue",
        (
            "The walking club first agreed to meet by the {old}. After a look at the "
            "work going on in the park, the leader moved the meeting point to the {new}."
        ),
    ),
    (
        "library hall museum school theater",
        (
            "The town choir will give its free concert at the {new} instead of the {old}. "
            "The crowd is expected to be much bigger than last year."
        ),
    ),
    (
        "oak fence swing bench shed",
        (
            "The invitation to Sunday lunch said to gather by the {old} in the yard. "
            "The hosts have since asked everyone to meet by the {new} to help carry the food."
        ),
    ),
    (
        "bakery bank hotel bookstore cafe",
        (
            "The driver now wants the passengers to wait outside the {new}. "
            "The original stop outside the {old} turned out to be on a very busy corner."
        ),
    ),
    (
        "gym stage playground pool field",
        (
            "The coach told the team to gather near the {old} for a photo. "
            "Later the photographer found better light near the {new}, so the coach changed the meeting place."
        ),
    ),
    (
        "farm mill lake river hill",
        (
            "The painters are heading to the {new} for their lesson this week. "
            "Their teacher had planned to take them to the {old} but changed the destination yesterday."
        ),
    ),
    (
        "dock tower beach pier lighthouse",
        (
            "The first plan was to start the beach cleanup at the {old}. "
            "Once the supplies arrived, the organizers switched the starting point to the {new}."
        ),
    ),
    (
        "tent barn well tractor shed",
        (
            "The fair has moved its lost property table to the {new} from the {old}. "
            "The people coming to pick up lost things need to know about the move."
        ),
    ),
    (
        "station park church market hospital",
        (
            "For the bike ride, the guide picked a spot across from the {old} as the start. "
            "The new starting point is across from the {new}, on a quieter street."
        ),
    ),
    (
        "office classroom entrance lift staircase",
        (
            "Visitors on the school tour should now gather beside the {new} rather than beside "
            "the {old}. This keeps the group out of the way of the children."
        ),
    ),
)

_DIRECTIONS = (
    (
        "{p} had the first set of directions and [missed|read] the only note about the change. "
        "{p} followed the most recent directions they had seen. Where did {p} go?"
    ),
    (
        "Both sets of directions were still on the desk. In a hurry, {p} took the [older|newer] "
        "sheet and followed it exactly. Which place did {p} head for?"
    ),
    (
        "{p} knew the first plan. A call about the change came just [after|before] {p} set out. "
        "{p} answered all calls at home but none on the road. Which place did {p} set out for?"
    ),
    (
        "Dad passed on the first directions. Mum passed on the updated directions. "
        "{p} followed the directions from [Dad|Mum] without checking with anyone else. "
        "Which place did {p} head for?"
    ),
    (
        "{p} wrote the meeting place on a card. On hearing about the change, {p} "
        "[left|replaced] the original name on the card. Which place was on the card in the end?"
    ),
    (
        "The old sign was still up, but a volunteer stood beside it giving fresh directions. "
        "{p} followed the [sign|volunteer] to the letter. Which place did {p} head for?"
    ),
    (
        "The map was printed just [before|after] the change. It showed the plan in effect "
        "when it was printed. {p} went by the map alone. Which place did the map send {p} to?"
    ),
    (
        "{p} saved the first location and then the new one in separate messages. "
        "By mistake, {p} deleted the [second|first] message. Which place did the remaining message name?"
    ),
    (
        "The morning email gave the original directions. An evening email explained the change. "
        "{p} followed the directions in the [morning|evening] email. Which place did {p} head for?"
    ),
    (
        "The first directions went out to everyone. {p} was [absent|present] when the change "
        "was announced. Everyone there heard it, and no other update went out. "
        "What was the last meeting place {p} heard about?"
    ),
)


def _plans(rng):
    for nouns, opening in _PLANS:
        for choices, ending in zip(_draw_pairs(rng, nouns), _DIRECTIONS, strict=True):
            scene = (opening + " " + ending).format(
                old=choices[0], new=choices[1], p=rng.choice(_NAMES)
            )
            yield _versions(scene), ["the " + place for place in choices]


_PACKING = (
    (
        "hat scarf coat glove sock",
        (
            "At the end of the school trip, {p} put the lost {x} in the {u} bag "
            "and the lost {y} in the {v} bag."
        ),
    ),
    (
        "drum horn bell flute whistle",
        (
            "For music class, the {u} bag held the {x}. The {v} bag held the {y}. "
            "{p} had promised to bring both instruments back."
        ),
    ),
    (
        "pear peach plum lemon apple",
        (
            "At the fruit stand, {p} asked for separate bags. The seller slipped the {y} "
            "into the {v} bag and the {x} into the {u} bag."
        ),
    ),
    (
        "kite doll train bear boat",
        (
            "It was time to wrap the toys. Into the {v} bag went the {y}, "
            "and into the {u} bag went the {x}. {p} checked both bags."
        ),
    ),
    (
        "brush comb mirror towel sponge",
        (
            "While getting ready for a night away, {p} packed the {x} in the {u} bag. "
            "The {y} went in the {v} bag to keep the two things apart."
        ),
    ),
    (
        "hammer saw drill file wrench",
        (
            "The repair shop sent back two tools for {p}. Inside the {u} bag was "
            "the {x}, while the {v} bag contained the {y}."
        ),
    ),
    (
        "pen ruler pencil eraser marker",
        (
            "After the art lesson, {p} collected the supplies left on the table. "
            "The {v} bag was for the {y} and the {u} bag was for the {x}. "
            "{p} packed them that way."
        ),
    ),
    (
        "cup bowl plate jug spoon",
        (
            "At the yard sale, {p} bought two things for the kitchen. "
            "The {x} went into the {u} bag. The seller packed the {y} in the {v} bag."
        ),
    ),
    (
        "book map poster card letter",
        (
            "{p} wanted to keep two things dry on a rainy day. "
            "The {v} bag held the {y} and the {u} bag held the {x}."
        ),
    ),
    (
        "cake bun pie cookie roll",
        (
            "A baker packed two treats for {p} to take away. The baker used "
            "the {u} bag for the {x} and the {v} bag for the {y}."
        ),
    ),
)

# The first reading always selects the object originally packed in u.
_HANDLING = (
    (
        "On the way home, the [{v}|{u}] bag tore. {p} took the torn bag home "
        "and gave the other one to {q}. What did {q} get in the bag?"
    ),
    (
        "{q} took the {v} bag and {p} kept the {u} bag. At the door they traded bags. "
        "[{q}|{p}] opened the bag they had after the trade. What was inside it?"
    ),
    (
        "Later, {p} switched the contents of the two bags, then hung the [{v}|{u}] bag "
        "on a hook. Which item was hanging on the hook?"
    ),
    (
        "{p} laid the {u} bag on a chair and put the {v} bag on the floor. "
        "{q} picked up the bag on the [chair|floor] to carry it home. What did {q} carry home?"
    ),
    (
        "{p} put the [{u}|{v}] bag in a box and left the other bag on the table. "
        "{q} took the whole box away. Which item went away with {q}?"
    ),
    (
        "{q} was going to take the [{v}|{u}] bag, but changed their mind and took "
        "the other one instead. What did {q} end up taking?"
    ),
    (
        "For the bus ride, {p} put the {u} bag on the empty seat and the {v} bag "
        "under it. The bag [on|under] the seat was the only one {p} remembered to take. "
        "What did {p} take off the bus?"
    ),
    (
        "{p} handed the {u} bag to {q}, then handed over the {v} bag too. "
        "{q} returned the [second|first] bag and kept the other one. What did {q} keep?"
    ),
    (
        "At home, {p} emptied the [{u}|{v}] bag onto the table. The other bag "
        "stayed by the door without being opened. What did {p} put on the table?"
    ),
    (
        "{p} gave the [{v}|{u}] bag to {q} to look after. Later {p} spotted a hole "
        "in the bag they still had and moved its contents to a box. What went into the box?"
    ),
)


def _belongings(rng):
    for nouns, opening in _PACKING:
        colors = _draw_pairs(rng, "red blue green pink yellow")
        for choices, ending in zip(_draw_pairs(rng, nouns), _HANDLING, strict=True):
            p, q = rng.sample(_NAMES, 2)
            u, v, *_ = next(colors)
            scene = (opening + " " + ending).format(
                p=p, q=q, u=u, v=v, x=choices[0], y=choices[1]
            )
            yield _versions(scene), ["the " + item for item in choices]


_GROUPS = (
    (
        -1,
        (
            "The hens laid {start} eggs this morning. {p} used {change} of them for breakfast "
            "and saved the rest for baking. Each small cake takes {size} eggs. There is plenty "
            "of everything else. How many whole cakes can {p} make with the eggs left over?"
        ),
    ),
    (
        1,
        (
            "A row of seats at the fair takes {size} chairs. {p} found {start} chairs "
            "in the hall and brought in {change} more from the porch. There is room for all "
            "of them on the lawn. How many full rows can {p} set up?"
        ),
    ),
    (
        -1,
        (
            "{p} is putting flowers in jars for a party. Each jar needs {size} flowers "
            "to look full. Of the {start} flowers in the basket, {change} have broken stems "
            "and cannot be used. How many jars can {p} fill with the good flowers?"
        ),
    ),
    (
        1,
        (
            "At the school picnic, {start} children signed up for a game. Just before "
            "the game began, {change} more children joined in. The coach put them into teams "
            "of {size} and kept any extra players as helpers. How many full teams did the coach make?"
        ),
    ),
    (
        -1,
        (
            "A shop packs its rolls in bags of {size}. There are {start} fresh rolls on "
            "the counter. A customer buys {change} loose rolls before {p} starts packing the "
            "rest. How many full bags can {p} pack from the rolls still on the counter?"
        ),
    ),
    (
        1,
        (
            "{p} already has {start} tickets for the rides at the fair. A turn on the big "
            "slide costs {size} tickets. A friend gives {p} another {change} tickets. "
            "{p} wants to spend them all on the slide. How many turns can {p} afford now?"
        ),
    ),
    (
        -1,
        (
            "The art club needs to keep {change} sheets of paper for signs. {p} has "
            "{start} sheets in all and can use the rest to make little books. Each book "
            "takes {size} sheets. How many complete books can {p} make for the club?"
        ),
    ),
    (
        1,
        (
            "For a camping trip, {p} needs {size} batteries in each lamp. There are "
            "{start} fresh batteries in the kitchen drawer and {change} more in the garage. "
            "All the lamps are empty. How many lamps can {p} get working with those batteries?"
        ),
    ),
    (
        -1,
        (
            "{p} picked {start} apples for the school sale. Each basket for sale needs "
            "{size} apples. On the way to school, {p} gave {change} apples to a neighbor "
            "and kept the rest for the sale. How many full baskets can {p} put out?"
        ),
    ),
    (
        1,
        (
            "There are {start} clean towels on the shelf. The dryer has just finished "
            "another {change} towels. {p} folds all the clean towels into stacks of {size} "
            "and puts any extras beside the sink. How many complete stacks does {p} make?"
        ),
    ),
)

_NUMBERS = ("one", "two", "three", "four")


def _counts(rng, sign):
    # Change each of the three roles, including how many go into one group.
    amounts = {}
    for start, change, size in product(range(4, 17), range(2, 7), range(2, 6)):
        count = (start + sign * change) // size
        if 1 <= count <= len(_NUMBERS):
            amounts[start, change, size] = _NUMBERS[count - 1]

    for column in (0, 1, 2, 0, 1, 2, 0, 1, 2, 0):
        groups = {}
        for values in amounts:
            fixed = values[:column] + values[column + 1 :]
            groups.setdefault(fixed, []).append(values)
        pairs = [
            (a, b)
            for group in groups.values()
            for a, b in combinations(group, 2)
            if amounts[a] != amounts[b]
        ]
        a, b = rng.choice(pairs)
        answers = [amounts.pop(a), amounts.pop(b)]
        yield a, b, answers + [n for n in _NUMBERS if n not in answers]


def _groups(rng):
    for sign, story in _GROUPS:
        for a, b, options in _counts(rng, sign):
            name = rng.choice(_NAMES)
            pair = tuple(
                story.format(p=name, start=start, change=change, size=size)
                for start, change, size in (a, b)
            )
            yield pair, options


# Two independent needs have to be met at once. Each passage can either
# supply the changing need or hold one part of the answer fixed.
_SNACKS = (
    (
        (
            "{p} wants a [sweet|salty] snack for the trip. The crackers are salty, "
            "while the grapes are sweet."
        ),
        "grapes",
        "crackers",
    ),
    (
        (
            "The buns have nuts in them. The rolls are plain. For the trip, {p} "
            "wants something [with|without] nuts."
        ),
        "buns",
        "rolls",
    ),
    (
        (
            "{p} can only pack food from the [shelf|fridge] for today's trip. "
            "The cheese is in the fridge and the bread is on the shelf."
        ),
        "bread",
        "cheese",
    ),
    (
        (
            "At the snack stand the apples cost less than the pears. "
            "For the trip, {p} decides to take the fruit that costs [less|more]."
        ),
        "apples",
        "pears",
    ),
    (
        (
            "For a snack on the road, {p} wants something [soft|crunchy] to eat. "
            "The carrots are crunchy but the peaches are soft."
        ),
        "peaches",
        "carrots",
    ),
)

_DRINKS = (
    (
        (
            "There is cold juice in the cooler and hot tea in a flask. "
            "{p} would like a [hot|cold] drink."
        ),
        "tea",
        "juice",
    ),
    (
        (
            "{p} also needs a drink that comes in a [can|bottle]. "
            "The water comes in a bottle and the soda comes in a can."
        ),
        "soda",
        "water",
    ),
    (
        (
            "The milk is in a small carton. The juice is in a large carton. "
            "{p} wants to carry the [small|large] carton."
        ),
        "milk",
        "juice",
    ),
    (
        (
            "For a drink, {p} will take what is in the [red|blue] jug. "
            "The blue jug holds water and the red one holds lemonade."
        ),
        "lemonade",
        "water",
    ),
    (
        (
            "{p} likes a drink [with|without] sugar. The cook added sugar to the cocoa "
            "but left the tea plain."
        ),
        "cocoa",
        "tea",
    ),
)

_CLOTHES = (
    (
        (
            "{p} is getting dressed for a day out and wants [long|short] sleeves. "
            "The shirt has short sleeves and the sweater has long ones."
        ),
        "the sweater",
        "the shirt",
    ),
    (
        (
            "In the hall, the green coat has a hood. "
            "The brown coat has none. {p} wants a coat [with|without] a hood."
        ),
        "the green coat",
        "the brown coat",
    ),
    (
        (
            "Today {p} needs a top with [buttons|pockets]. "
            "The jacket has pockets but no buttons. The vest has buttons but no pockets."
        ),
        "the vest",
        "the jacket",
    ),
    (
        (
            "{p} has a thick red sweater and a thin white sweater. "
            "For today's outing {p} would like the [lighter|heavier] one. The thick one weighs more."
        ),
        "the white sweater",
        "the red sweater",
    ),
    (
        (
            "{p} bought the striped shirt last week and the plain shirt last year. "
            "Today {p} wants to wear the [newer|older] shirt."
        ),
        "the striped shirt",
        "the plain shirt",
    ),
)

_SHOES = (
    (
        (
            "The boots come up to the knee and the shoes stop at the ankle. "
            "{p} wants something that ends at the [ankle|knee]."
        ),
        "the shoes",
        "the boots",
    ),
    (
        (
            "There are two pairs of shoes by the door. The black pair has laces "
            "and the tan pair slips on without any. {p} wants shoes [with|without] laces."
        ),
        "the black shoes",
        "the tan shoes",
    ),
    (
        (
            "For the walk, {p} needs the pair with the [soft|firm] soles. "
            "The sandals have firm soles and the sneakers have soft soles."
        ),
        "the sneakers",
        "the sandals",
    ),
    (
        (
            "The boots are still muddy from yesterday, but the sneakers are clean. "
            "{p} plans to wear the [clean|muddy] pair today."
        ),
        "the sneakers",
        "the boots",
    ),
    (
        (
            "{p} will wear the shoes kept [upstairs|downstairs]. "
            "The brown shoes are downstairs in the hall and the red shoes are upstairs by the bed."
        ),
        "the red shoes",
        "the brown shoes",
    ),
)

_DRIVERS = (
    (
        (
            "The club needs a driver for [Saturday|Sunday]. "
            "Joe can drive only on Sunday and Beth can drive only on Saturday."
        ),
        "Beth",
        "Joe",
    ),
    (
        (
            "The driver for the club needs to bring a [van|truck]. "
            "Lin can bring a truck, while Paul can bring a van."
        ),
        "Paul",
        "Lin",
    ),
    (
        (
            "For the club outing, only one driver knows the way to the [lake|park]. "
            "Fran knows the park route and Dan knows the lake route."
        ),
        "Dan",
        "Fran",
    ),
    (
        (
            "Ann can drive only in the morning. Pat can drive only in the afternoon. "
            "The club needs someone to drive in the [morning|afternoon]."
        ),
        "Ann",
        "Pat",
    ),
    (
        (
            "The club wants a driver who lives near the [mill|school]. "
            "Sue lives across town by the school and Mike lives next to the mill."
        ),
        "Mike",
        "Sue",
    ),
)

_COOKS = (
    (
        (
            "For lunch, the club needs a cook who can make [soup|pizza]. "
            "Jack makes only pizza and Eve makes only soup."
        ),
        "Eve",
        "Jack",
    ),
    (
        (
            "The cook must bring a [stove|grill]. Of the two cooks, "
            "Ken can only bring a stove and May can only bring a grill."
        ),
        "Ken",
        "May",
    ),
    (
        (
            "There are two cooks to choose from. Jo offered to cook for free. "
            "Rob asked for a fee. The club picked the [paid|unpaid] cook."
        ),
        "Rob",
        "Jo",
    ),
    (
        (
            "As for the cooks, Sal works only indoors and Neil works only outdoors. "
            "The meal needs to be cooked [outside|inside] this time."
        ),
        "Neil",
        "Sal",
    ),
    (
        (
            "The club also needs a cook for [breakfast|dinner]. "
            "Meg is free only for dinner and Al is free only for breakfast."
        ),
        "Al",
        "Meg",
    ),
)

_PAPER = (
    (
        (
            "{p} is wrapping a gift and needs paper [with|without] a pattern. "
            "The gold paper has stars all over it and the pink paper is plain."
        ),
        "gold paper",
        "pink paper",
    ),
    (
        (
            "The silver paper is shiny, but the blue paper is dull. "
            "{p} wants a [dull|shiny] finish on the gift."
        ),
        "blue paper",
        "silver paper",
    ),
    (
        (
            "{p} is wrapping a gift for a [child|teacher]. At this shop the staff use yellow paper "
            "for teachers and green paper for children."
        ),
        "green paper",
        "yellow paper",
    ),
    (
        (
            "{p} wants to use the [thick|thin] paper for a gift. "
            "There is a thin sheet of white paper and a thick sheet of red paper."
        ),
        "red paper",
        "white paper",
    ),
    (
        (
            "To wrap a gift, {p} wants the paper on the [upper|lower] shelf. "
            "The purple paper sits on the shelf above the orange paper."
        ),
        "purple paper",
        "orange paper",
    ),
)

_RIBBON = (
    (
        (
            "The black ribbon is longer than the cream ribbon. "
            "For the bow, {p} wants the [shorter|longer] ribbon."
        ),
        "cream ribbon",
        "black ribbon",
    ),
    (
        (
            "To tie it up, {p} needs a [wide|narrow] ribbon. "
            "The blue ribbon is wide and the white ribbon is narrow."
        ),
        "blue ribbon",
        "white ribbon",
    ),
    (
        (
            "The red ribbon comes in a roll and the gold ribbon comes in short strips. "
            "{p} wants ribbon sold in [strips|rolls]."
        ),
        "gold ribbon",
        "red ribbon",
    ),
    (
        (
            "{p} also wants the ribbon that costs [more|less]. "
            "The silver ribbon costs twice as much as the green ribbon."
        ),
        "silver ribbon",
        "green ribbon",
    ),
    (
        (
            "{p} plans to use ribbon from the [box|drawer]. "
            "The yellow ribbon is in the drawer and the pink ribbon is in the box."
        ),
        "pink ribbon",
        "yellow ribbon",
    ),
)

_NEEDS = (
    (_SNACKS, _DRINKS, "Which snack and drink should {p} take?"),
    (_CLOTHES, _SHOES, "Which two things should {p} wear?"),
    (_DRIVERS, _COOKS, "Which driver and cook fit the club's plans?"),
    (_PAPER, _RIBBON, "Which paper and ribbon should {p} use?"),
)


def _needs(rng):
    for index, (left, right, question) in enumerate(_NEEDS):
        for n, (first, second) in enumerate(product(left, right)):
            name = rng.choice(_NAMES)
            parts = [_versions(part[0].format(p=name)) for part in (first, second)]
            changing = (index + n) % 2
            fixed = rng.randrange(2)
            pair = []
            answers = []
            for reading in (0, 1):
                a, b = (reading, fixed) if changing == 0 else (fixed, reading)
                pair.append(
                    " ".join((parts[0][a], parts[1][b], question.format(p=name)))
                )
                answers.append(first[a + 1] + " and " + second[b + 1])
            options = [a + " and " + b for a, b in product(first[1:], second[1:])]
            yield pair, answers + [o for o in options if o not in answers]


def items(seed: int):
    """Yield 100 pairs per family with 25 uses of each position on each side."""
    rng = Random(seed)
    records = []
    for offset, (family, generate) in enumerate(
        (
            ("plans", _plans),
            ("belongings", _belongings),
            ("groups", _groups),
            ("needs", _needs),
        )
    ):
        positions = list(permutations(range(4), 2)) * 8
        positions.extend((i, (i + 1 + offset % 3) % 4) for i in range(4))
        rng.shuffle(positions)
        for (i, j), (pair, choices) in zip(positions, generate(rng), strict=True):
            a, b = pair
            first, second, *rest = choices
            if rng.randrange(2):
                a, b = b, a
                first, second = second, first
            rng.shuffle(rest)
            options = [
                first if k == i else second if k == j else rest.pop() for k in range(4)
            ]
            records.append(
                {
                    "family": family,
                    "options": options,
                    "a": a + "\nAnswer:",
                    "b": b + "\nAnswer:",
                    "i": i,
                    "j": j,
                }
            )
    rng.shuffle(records)
    yield from records
