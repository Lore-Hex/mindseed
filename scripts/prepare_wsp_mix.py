# SPDX-License-Identifier: Apache-2.0
"""Build a public MS-50M scratch trial. Replace only 50M unmarked web targets."""

import argparse
import itertools
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_format_trials as trials
import score_wsp50 as score
from prepare_reasoning import WIDTH, exclusions, placements
from score_wsp50 import sft, wsp

from mindseed import pack

WORKED, TOOLS = 30_000_000, 20_000_000


def construct(bits):
    """One exact-match ReLU per minority row of a nonconstant Boolean function."""
    n = len(bits).bit_length() - 1
    if not 2 <= n <= 5 or len(bits) != 2**n or set(bits) != {"F", "T"}:
        raise ValueError("bad table")
    points = list(itertools.product((0, 1), repeat=n))
    invert = bits.count("T") > len(bits) // 2
    rows = [x for x, bit in zip(points, bits, strict=True) if (bit == "T") != invert]
    weights = [[2 * i - 1 for i in x] for x in rows]
    net = [weights, [1 - sum(x) for x in rows], [[-1 if invert else 1] * len(rows)], [int(invert)]]
    if score.table(net, n, len(rows)) != bits:
        raise ValueError("construction verification")
    answer = ";".join(k + "=" + json.dumps(v, separators=(",", ":"))
                      for k, v in zip(("W1", "b1", "W2", "b2"), net, strict=True))
    return answer


def worked(args, holdout, rng, stats):
    forbidden, functions = set(), set()
    for split, pin in score.SPLITS.items():
        for row in sft.checked_rows(args.test / (split + ".jsonl"), pin):
            forbidden.add(sft.question(row["prompt"]))
            if row["task"] == "construct":
                functions.add(row["answer"])
    train = list(sft.external(args.train))
    templates = {}
    blocked = set()
    for row in sft.checked_rows(args.train / "train.jsonl", sft.TRAIN):
        if row["task"] == "construct":
            template = row["prompt"]
            if row["answer"] in functions:
                blocked.add(sft.question(template))
            templates[row["n_inputs"]] = template
    rng.shuffle(train)
    for q, a, work in train:
        if q in forbidden or q in blocked or holdout.matches(q + " " + a + " " + (work or "")):
            stats["excluded"] += 1
            continue
        stats["hf"] += 1
        yield q, a, work
    # Extend construction beyond the finite set of three-input functions.
    template = templates[3]
    suffix = template.split("hidden ReLU units", 1)[1]
    for number in rng.sample(range(1, 65535), k=65534):
        bits = format(number, "016b").replace("0", "F").replace("1", "T")
        if bits in functions:
            continue
        functions.add(bits)
        order = ", ".join(str(list(x)) for x in itertools.product((0, 1), repeat=4))
        q = sft.question(f"Write the weights of a neural network that computes this function, "
                         f"y for every input in the order {order}, with T for 1 and F for 0: {bits}\n"
                         f"The network has 4 inputs, at most 8 hidden ReLU units{suffix}")
        a = construct(bits)
        if q in forbidden or holdout.matches(q + " " + a):
            raise ValueError("overlap")
        stats["generated"] += 1
        yield q, a, None


def demonstrations(tok, examples):
    for batch in itertools.batched(examples, 512):
        for prompt, completion in sft.encode(tok, batch):
            ids = np.asarray(prompt + completion, dtype="<u2")
            # Separate only long explanations, not short answers, at context boundaries.
            for start in range(0, len(ids), WIDTH):
                yield ids[start:start + WIDTH]


def trajectories(rng):
    """Sample new repairs with larger axis errors, solvable in <=7 writes plus STOP."""
    _, held, hard = wsp.problems()
    forbidden = {tuple(x) for x in wsp.response(torch.cat((held, hard))).tolist()}
    basis = (wsp.DIRECTIONS @ wsp.PROBES.T).relu().tolist()
    directions = wsp.DIRECTIONS.tolist()
    seen = set()
    for _ in range(3_000_000):
        coeff = [rng.randint(-3, 3) for _ in range(2)] + [rng.randint(-6, 6) for _ in range(4)]
        if max(map(abs, coeff)) < 4 or sum((abs(x) + 2) // 3 for x in coeff) > 7:
            continue
        state = tuple(sum(c * v for c, v in zip(coeff, col, strict=True)) for col in zip(*basis))
        if state in seen:
            continue
        steps = []
        while state not in forbidden and max(map(abs, state)) <= wsp.LIMIT:
            u, v = coeff[:2]
            if (u, v) != (state[0] + state[3] - state[4], state[0] + state[2] - state[5]):
                raise ValueError("inconsistent mixed coefficients")
            if not any(coeff):
                if any(state):
                    raise ValueError("incorrect final residual")
                seen.add(steps[0][0])
                steps.append((state, "0 0 stop"))
                yield steps
                break
            i = next(i for i, x in enumerate(coeff) if x)
            gain = min(3, max(-3, coeff[i]))
            a, b = directions[i]
            steps.append((state, f"{u} {v} write_relu {a} {b} {gain}"))
            state = tuple(x - gain * y for x, y in zip(state, basis[i], strict=True))
            coeff[i] -= gain


def tools(tok, rng, stats):
    yield from demonstrations(tok, sft.tools())
    for batch in itertools.batched(trajectories(rng), 512):
        pairs = ((sft.observation(state), text, None) for seq in batch for state, text in seq)
        encoded = demonstrations(tok, pairs)
        for seq in batch:
            stats["trajectories"] += 1
            stats["steps"] += len(seq)
            ids = np.concatenate([next(encoded) for _ in seq])
            if len(ids) > WIDTH:
                raise ValueError("trajectory does not fit")
            yield ids


def fit(stream, budget):
    """Close the exact budget by exchanging at most one earlier record."""
    selected, by_size = [], {}
    left = budget
    for ids in stream:
        n = len(ids)
        if not 0 < n <= WIDTH:
            raise ValueError("invalid example size")
        if n <= left:
            by_size[n] = len(selected)
            selected.append(ids)
            left -= n
        elif n - left in by_size:
            selected[by_size[n - left]] = ids
            left = 0
        if not left:
            return selected
    raise ValueError(f"not enough whole records, missing {left} of {budget} targets")


def build(args):
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, mode=0o700, exist_ok=False)
    tok = sft.tokenizer(args.original / "tokenizer.model")
    qa, _, targets, plan = trials.schedule(args.books, args.qa)
    rng = random.Random(282)
    counts = Counter()
    holdout = exclusions(args.dev, args.arc)
    examples = worked(args, holdout, rng, counts)
    selected = []
    for name, stream, budget in (("worked", demonstrations(tok, examples), WORKED),
                                 ("tools", tools(tok, rng, counts), TOOLS)):
        docs = fit(stream, budget)
        if sum(map(len, docs)) != budget:
            raise ValueError("token accounting")
        selected.extend(docs)
        print(name, len(docs), budget, "candidate counts", dict(counts), flush=True)
    groups = trials.reader.group(selected)
    rng.shuffle(groups)
    data = np.full((len(groups), WIDTH), 65535, dtype="<u2")
    for row, group in zip(data, groups, strict=True):
        ids = np.concatenate(group)
        row[:len(ids)] = ids
    if np.count_nonzero(data != 65535) != WORKED + TOOLS:
        raise ValueError("packed count")
    _, slots = placements(plan, sorted(targets), (qa != 65535).sum(axis=1),
                          97744, len(groups), extend=True)
    args.variant = "wsp"
    trials.write(args, np.sort(slots), data)
    pack.atomic(args.output / "wsp.json", pack.canonical({
        "worked": WORKED, "tools": TOOLS, "windows": len(groups), "candidates": dict(counts)}))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "books", "qa", "output", "train", "test", "dev", "arc"):
        parser.add_argument(key, type=Path)
    build(parser.parse_args())
