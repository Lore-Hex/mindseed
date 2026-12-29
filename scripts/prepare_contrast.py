# SPDX-License-Identifier: Apache-2.0
"""Paired changes of evidence for the public Format comparison; no model inputs."""

import argparse
import hashlib
import itertools
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_format_trials as trials
import prepare_reader as reader
import prepare_reasoning as prep

from mindseed import mix, pack

NAMES = [
    "Lena",
    "Evan",
    "Priya",
    "Theo",
    "Mira",
    "Luis",
    "Vera",
    "Samira",
    "Oscar",
    "Leo",
    "June",
    "Mina",
    "Noah",
    "Zara",
    "Nell",
    "Ivan",
]
LABELS = [
    "copper",
    "silver",
    "gold",
    "green",
    "blue",
    "orange",
    "white",
    "gray",
    "black",
    "pink",
    "purple",
    "red",
    "yellow",
    "violet",
]
SITES = [
    "Harbor",
    "Summit",
    "Canyon",
    "Valley",
    "Forest",
    "Creek",
    "Bridge",
    "River",
    "Lake",
    "Hill",
    "Meadow",
    "Ridge",
]
OBJECTS = [
    "scarf",
    "lantern",
    "drum",
    "brush",
    "basket",
    "rope",
    "mirror",
    "whistle",
    "towel",
    "ribbon",
    "compass",
    "hammer",
]


def stories(rng):
    """Change two assignments, not the question or order of the evidence."""
    for i in itertools.count():
        names = rng.sample(NAMES, rng.randint(3, 5))
        sites = rng.sample(SITES, len(names))
        things = rng.sample(OBJECTS, len(names))
        colors = rng.sample(LABELS, len(names))
        target = rng.randrange(2)
        key = names[target]
        kind = i % 4
        facts = []
        if kind == 0:
            intro = "At the end of the expedition each volunteer brought a different item."
            frame = rng.choice(
                ("{} returned with a {}.", "{} carried a {}.", "For {}, the item was a {}.")
            )
            question = rng.choice((f"What did {key} bring?", f"Which item was recorded for {key}?"))
            values = things
        elif kind == 1:
            intro = "Each group used one station for the entire afternoon."
            facts = [
                f"{person} worked at {site}." for person, site in zip(names, sites, strict=True)
            ]
            names = sites
            frame = rng.choice(("The equipment at {} was a {}.", "The {} station received a {}."))
            question = rng.choice(
                (
                    f"What equipment was available to {key}?",
                    f"Which item did the station where {key} worked receive?",
                )
            )
            values = things
        elif kind == 2:
            intro = f"The draft list sent {names[0]} to {sites[1]} and {names[1]} to {sites[0]}. It was withdrawn at noon."
            frame = rng.choice(
                ("The final destination for {} was {}.", "Under the revised plan {} headed to {}.")
            )
            question = rng.choice(
                (
                    f"Where was {key} sent in the end?",
                    f"Which destination does the new plan give for {key}?",
                )
            )
            values = sites
        else:
            intro = "The exhibition labels identify the maker by the color of the frame."
            frame = rng.choice(("{} chose the {} frame.", "The entry from {} used a {} frame."))
            question = rng.choice(
                (
                    f"Who chose the {colors[target]} frame?",
                    f"Whose work had a {colors[target]} frame?",
                )
            )
            values = colors
        order = rng.sample(range(len(names) + len(facts)), len(names) + len(facts))
        records = []
        for flip in (0, 1):
            assigned = values.copy()
            if flip:
                assigned[0], assigned[1] = assigned[1], assigned[0]
            sentences = facts + [frame.format(a, b) for a, b in zip(names, assigned, strict=True)]
            text = " ".join(sentences[j] for j in order)
            answer = names[target ^ flip] if kind == 3 else assigned[target]
            records.append((f"[Field notes] {intro} {text}\nQuestion: {question}\nAnswer:", answer))
        yield records


def readings(train, rng):
    """Switch the assignment of authentic questions to readers. Never falsify source facts."""
    groups = defaultdict(dict)
    for prompt, answers in reader.questions(train):
        passage, _, question = prompt.rpartition("\nQuestion: ")
        if answers and answers[0].strip() and len(answers[0]) <= 70 and answers[0] in passage:
            groups[passage][question.removesuffix("\nAnswer:")] = answers[0]
    # Take at most three distinct pairs per passage, in separate passes.
    choices = [[], [], []]
    for passage, questions in groups.items():
        eligible = [
            (a, b)
            for a, b in itertools.combinations(questions, 2)
            if not any(questions[i].lower() in questions[j].lower() for i, j in ((a, b), (b, a)))
        ]
        rng.shuffle(eligible)
        for queue, (a, b) in zip(choices, eligible, strict=False):
            queue.append((passage, a, b))
    for queue in choices:
        rng.shuffle(queue)
        for passage, a, b in queue:
            names = rng.sample(NAMES, 2)
            target = rng.randrange(2)
            person = names[target]
            instruction = rng.choice(
                (
                    f"Give the short answer to {person}'s question.",
                    f"How would you answer {person} using the passage?",
                    f"What is the answer for {person}?",
                )
            )
            if rng.getrandbits(1):
                a, b = b, a
            records = []
            for u, v in ((a, b), (b, a)):
                prompt = (
                    f"{passage}\n{names[0]}: {u}\n{names[1]}: {v}\nQuestion: {instruction}\nAnswer:"
                )
                records.append((prompt, groups[passage][(u, v)[target]]))
            yield records


def stage(tok, pairs, holdout, cap, rng):
    # Keep twins out of each other's causal context and all original QA loss masks intact.
    seen, halves, stats = set(), ([], []), Counter()
    total = 0
    for batch in itertools.batched(pairs, 256):
        accepted = []
        for pair in batch:
            if pair[0][1] == pair[1][1]:
                raise ValueError("unchanged answer")
            texts = [prompt + " " + answer for prompt, answer in pair]
            digests = [hashlib.sha256(text.encode()).digest() for text in texts]
            if seen.intersection(digests) or any(holdout.matches(text) for text in texts):
                stats["rejected"] += 1
                continue
            seen.update(digests)
            rng.shuffle(texts)
            accepted.extend(texts)
        if not accepted:
            continue
        encoded = tok.encode(
            accepted, add_bos=True, add_eos=True, num_threads=6, return_type="numpy"
        )
        for a, b in itertools.batched(encoded, 2):
            n = len(a) + len(b)
            if max(len(a), len(b)) > reader.WIDTH or total + n > cap:
                stats["over_limit"] += 1
                continue
            halves[0].append(a.astype("<u2"))
            halves[1].append(b.astype("<u2"))
            total += n
        if total >= cap - 256:
            break
    if not total:
        raise ValueError("empty contrast stage")
    groups = reader.group(halves[0]) + reader.group(halves[1])
    rng.shuffle(groups)
    print({"pairs": len(halves[0]), "targets": total, "windows": len(groups), **stats}, flush=True)
    return groups


def build(args):
    import sentencepiece as spm

    vocab = pack.limited(args.original / "tokenizer.model", 1024**2)
    if pack.digest(vocab) != mix.load(args.original, mix.MS50_ROOT)["vocab_sha256"]:
        raise ValueError("wrong tokenizer")
    tok = spm.SentencePieceProcessor(model_proto=vocab)
    qa, _, targets, plan = trials.schedule(args.books, args.qa)
    holdout = prep.exclusions(args.dev, args.arc)
    groups = []
    for source, cap in (
        (stories(random.Random(49501)), 20_000_000),
        (readings(args.train, random.Random(49502)), 35_000_000),
    ):
        groups.extend(stage(tok, source, holdout, cap, random.Random(49503)))
    data = np.full((len(groups), reader.WIDTH), 65535, dtype="<u2")
    for row, group in zip(data, groups, strict=True):
        tokens = np.concatenate(group)
        row[: len(tokens)] = tokens
    lengths = (qa != 65535).sum(axis=1)
    _, slots = prep.placements(plan, sorted(targets), lengths, 97744, len(groups), extend=True)
    # Order the two stages; shuffled sequences within each stage.
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    args.variant = "contrast"
    trials.write(args, np.sort(slots), data)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "books", "qa", "output", "train", "dev", "arc"):
        parser.add_argument(key, type=Path)
    build(parser.parse_args())
