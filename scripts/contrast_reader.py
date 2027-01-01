# SPDX-License-Identifier: Apache-2.0
"""Contrast: spend 24M Relay targets on matched second-search decisions."""

import argparse
import hashlib
import json
import os
import random
import sys
from collections import Counter
from itertools import batched
from pathlib import Path

import numpy as np
import sentencepiece as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import neon_lessons as neon
import relay_reader as relay
from bridge_lookup import span
from bridge_tasks import hotpot, prompt
from relay_reader import MARK, base, bridge

from mindseed import local, pack

PRIOR = json.loads((base.published.META / "relay-reader/inputs.json").read_bytes())
SHARED = {k: v for k, v in PRIOR["sections"].items() if k != "neon"}
QUOTAS = {k: relay.QUOTAS[k] for k in SHARED}
QUOTAS.update(retained=16_000_000, contrast=24_000_000)


def natural(rows, held):
    """Two independent, explicit links; never show either answer to the model."""
    for row in rows:
        parts = list(hotpot(row))
        if len(parts) != 3:
            continue
        (start, anchor), (link, target), (full, answer) = parts
        doc = link.rsplit("\nQuestion:", 1)[0]
        if not (span(anchor, doc) and span(target, doc) and span(anchor, start)):
            continue
        if span(target, start) or held.matches(full) or answer.casefold() in link.casefold():
            continue
        if anchor.casefold() in target.casefold() or target.casefold() in anchor.casefold():
            continue
        yield doc, row["question"].strip(), target, anchor, answer


def combined(pool, rng):
    # Change the competing document twice without changing the true support.
    for _ in range(3):
        rng.shuffle(pool)
        for left, right in batched(pool[: len(pool) // 2 * 2], 2):
            if any(
                word.casefold() in (other[0] + " " + other[1]).casefold()
                for side, other in ((left, right), (right, left))
                for word in side[2:]
            ):
                continue
            doc = left[0] + "\n" + right[0]
            yield "hotpot", doc, ((left[1], left[2]), (right[1], right[2]))


# Entity type, subject description, pairs of roles in plain English.
TOPICS = (
    ("work", "film", "directed", "produced", "edited"),
    ("work", "novel", "wrote", "illustrated", "translated"),
    ("work", "album", "produced", "recorded", "mixed"),
    ("firm", "company", "founded", "acquired", "managed"),
    ("event", "tournament", "won", "organized", "sponsored"),
    ("event", "exhibition", "curated", "opened", "financed"),
    ("vessel", "ship", "designed", "captained", "commissioned"),
    ("press", "publishing house", "established", "led", "purchased"),
)
ATTRIBUTES = (
    "Where was the person who {verb} {name} born?",
    "Which university did the person who {verb} {name} attend?",
    "Who employed the person who {verb} {name}?",
    "What is the nationality of the person who {verb} {name}?",
    "The person who {verb} {name} was born in which year?",
    "What award did the person who {verb} {name} receive?",
)


def swaps(rng):
    """Intervene on role assignment, without changing either question or name inventory."""
    while True:
        kind, description, *roles = rng.choice(TOPICS)
        used = set()
        subject = neon._entity(rng, kind, used)
        a = neon._entity(rng, "person", used)
        b = neon._entity(rng, "person", used, a if rng.randrange(2) else None)
        c = neon._entity(rng, "person", used)
        rng.shuffle(roles)
        template = rng.choice(ATTRIBUTES)
        questions = [template.format(name=subject, verb=v) for v in roles[:2]]
        order = rng.sample(range(3), 3)
        year = rng.randint(1920, 2025)
        style = rng.randrange(4)
        for names in ((a, b, c), (b, a, c)):
            facts = [(roles[i], names[i]) for i in order]
            (v, x), (w, y), (z, t) = facts
            doc = (
                f"{subject} is a {year} {description} {v} by {x}, {w} by {y} and {z} by {t}.",
                f"In {year}, {x} {v} the {description} {subject}. It was {w} by {y}. {t} {z} it.",
                f"The {description} {subject} was {v} by {x}. {y} {w} it and {t} {z} it.",
                f"{x} {v} {subject}, a {description} that {y} {w} in {year}. It was {z} by {t}.",
            )[style]
            yield "swap", doc, tuple(zip(questions, names[:2], strict=True))


def encode(groups, tok, held, rng):
    """Admit both prompts or neither. A group shares its random loss mask."""
    seen = set()
    for batch in batched(groups, 512):
        rows = []
        for source, doc, pair in batch:
            if len(pair) != 2 or pair[0][0] == pair[1][0] or pair[0][1] == pair[1][1]:
                raise ValueError("need competing questions and titles")
            if any(not span(t, doc) or span(t, q) or held.matches(q) for q, t in pair):
                continue
            if held.matches(doc):
                continue
            rows.extend((source, prompt(q, doc, "Search"), title) for q, title in pair)
        if not rows:
            continue
        sources, prompts, labels = zip(*rows, strict=True)
        x = tok.encode(list(prompts), add_bos=True, num_threads=3)
        y = tok.encode(list(labels), add_eos=True, num_threads=3)
        for i in range(0, len(rows), 2):
            pair = ((x[i], y[i]), (x[i + 1], y[i + 1]))
            if any(len(p) + len(t) > bridge.WIDTH or not 2 <= len(t) <= 16 for p, t in pair):
                continue
            keys = {hashlib.sha256(np.asarray(p, dtype="<u2")).digest() for p, _ in pair}
            if len(keys) != 2 or keys & seen or y[i] == y[i + 1]:
                continue
            seen.update(keys)
            mark = MARK if sources[i] == "hotpot" or rng.randrange(8) == 0 else 0
            docs = tuple(np.asarray(p + [v + mark for v in t], dtype="<u2") for p, t in pair)
            yield sources[i], docs


def pack_pairs(rows, quota, file):
    """Use a small tail of complete pairs to hit the exact quota without splitting a pair."""
    counts, tokens = Counter(), Counter()

    def emit(source, pair):
        for ids in pair:
            file.write(len(ids).to_bytes(2, "little"))
            file.write(ids.tobytes())
            counts[source] += 1
            tokens[source] += len(ids)

    left, tail = quota, []
    for source, pair in rows:
        n = sum(map(len, pair))
        if left > 4096:
            emit(source, pair)
            left -= n
            continue
        tail.append((source, pair, n))
        if len(tail) == 512:
            break
    choices = {0: []}
    for i, (_, _, size) in enumerate(tail):
        for total, items in list(choices.items()):
            if total + size <= left:
                choices.setdefault(total + size, items + [i])
        if left in choices:
            break
    if left not in choices:
        raise ValueError("cannot meet quota with intact pairs")
    for index in choices[left]:
        emit(*tail[index][:2])
    return {"examples": dict(counts), "tokens": dict(tokens)}


def generate(args):
    tok = sp.SentencePieceProcessor(
        model_file=str(
            base.reading.checked(args.cache / "ms-50m-1b/tokenizer.model", base.published.VOCAB_PIN)
        )
    )
    held = base.sources.exclusions(args.cache / "dev-v2.0.json", args.arc)
    pool = list(natural(base.sources.rows(args.original, "hotpot"), held))
    if len(pool) != 10268:
        raise ValueError("changed natural pool")
    print("eligible HotpotQA links", len(pool), flush=True)

    def lessons():
        yield from combined(pool, random.Random(817))
        yield from swaps(random.Random(818))

    old = base.reading.checked(
        args.cache / "relay-reader/neon.u16", PRIOR["sections"]["neon"]["sha256"]
    )
    frames = relay.read_frames(np.memmap(old, dtype="<u2", mode="r"))
    for kind in ("retained", "contrast"):
        path = args.out / f"{kind}.u16"
        with path.open("xb") as f:
            if kind == "retained":
                info = bridge.framed((("neon", ids) for ids in frames), QUOTAS[kind], f)
            else:
                info = pack_pairs(encode(lessons(), tok, held, random.Random(819)), QUOTAS[kind], f)
        info["sha256"] = local.file_hash(path)
        info["marked"] = int(np.count_nonzero(np.memmap(path, dtype="<u2", mode="r") >= MARK))
        pack.atomic(path.with_suffix(".json"), pack.canonical(info))
        print(kind, info, flush=True)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("generate", "assemble"))
    for name in ("cache", "original", "arc", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)
    if args.step == "generate":
        generate(args)
    else:
        relay.assemble(args, recipe="format-contrast1b", quotas=QUOTAS, shared=SHARED)


if __name__ == "__main__":
    main()
