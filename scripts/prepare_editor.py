# SPDX-License-Identifier: Apache-2.0
"""Second pretraining-only MS-50M WSP mix. Never reads a checkpoint."""

import argparse
import itertools
import os
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_wsp_mix as base
from prepare_wsp_mix import WIDTH, score, sft, trials, wsp

from mindseed import pack

FIRST_WINDOWS = 49556
GAINS = (-3, -2, -1, 1, 2, 3)
SEED = 1805


def repairs(rng, holdout, forbidden):
    """All one-parameter output edits, batch checked for a unique solution."""
    for _ in range(600):
        n = rng.choice((2, 3, 3, 4))
        k = rng.integers(3, 5) if n < 4 else rng.integers(5, 9)
        xs = list(itertools.product((0, 1), repeat=n))
        x = np.array(xs)
        w = rng.integers(-2, 3, size=(512, k, n))
        b = rng.integers(-2, 3, size=(512, k))
        v = rng.integers(-2, 3, size=(512, k + 1))
        h = np.maximum(0, x @ w.transpose(0, 2, 1) + b[:, None])
        features = np.concatenate([h, np.ones((512, len(x), 1), dtype=int)], axis=2)
        z = (features * v[:, None, :]).sum(-1)
        all_z = z[..., None, None] + features[..., None] * (np.arange(-2, 3) - v[:, None, :, None])
        codes = ((all_z > 0) * (1 << np.arange(len(x)))[None, :, None, None]).sum(1)
        for i, grid in enumerate(codes):
            distinct, positions, counts = np.unique(grid, return_index=True, return_counts=True)
            positions = positions[(counts == 1) & (distinct != 0) & (distinct != 2**len(x) - 1)]
            if not len(positions):
                continue
            j, col = divmod(int(rng.choice(positions)), 5)
            goal = "".join("T" if a > 0 else "F" for a in all_z[i, :, j, col])
            actual = "".join("T" if a > 0 else "F" for a in z[i])
            if actual == goal:
                raise ValueError("unchanged")
            raw = [w[i].tolist(), b[i].tolist(), [v[i, :-1].tolist()], [int(v[i, -1])]]
            if tuple(itertools.chain(w[i].flat, b[i], v[i])) in forbidden:
                continue
            key = f"W2[0][{j}]" if j < k else "b2[0]"
            ans = f"{key}={col - 2}"
            order = ", ".join(str(list(p)) for p in xs)
            text = (f"A neural network has {n} inputs, one hidden layer of {k} ReLU units and one output unit:\n"
                    "h = relu(W1 x + b1), z = W2 h + b2, and the output is y = 1 if z > 0 else 0.\n"
                    "Every parameter is an integer from -2 to 2. Indices start at 0.\n\n"
                    f"W1 = {raw[0]}\nb1 = {raw[1]}\nW2 = {raw[2]}\nb2 = {raw[3]}\n\n"
                    f"Target y in the order {order}, with T for 1 and F for 0: {goal}\n"
                    f"Current z = {z[i].tolist()}, so it computes {actual}.\n"
                    "Exactly one integer edit to W2 or b2 fixes it. Give NAME[i][j]=v or NAME[i]=v.")
            check = (f"Changing {key} by {col - 2 - v[i,j]} changes z to "
                     f"{all_z[i, :, j, col].tolist()}. Thresholding at zero gives {goal}.")
            row = {"task": "repair_output", "n_inputs": n, "n_hidden": k, "prompt": text, "answer": ans}
            if not score.correct(row, ans):
                raise ValueError("invalid repair")
            if not holdout.matches(text + " " + check):
                yield sft.question(text), ans, check


def excluded_nets(folder):
    import re

    out = set()
    for split, pin in score.SPLITS.items():
        for row in sft.checked_rows(folder / (split + ".jsonl"), pin):
            if row["task"] == "construct":
                continue
            lines = re.findall(r"^(?:W[12]|b[12]) = (.+)$", row["prompt"], re.MULTILINE)
            if len(lines) != 4:
                raise ValueError("unexpected evaluation format")
            out.add(tuple(map(int, re.findall(r"-?\d+", " ".join(lines)))))
    return out


def patch_prompt(features, target):
    lines = [f"{i}: " + " ".join(map(str, col)) for i, col in enumerate(features)]
    return ("Readout repair: add a gain from -3,-2,-1,1,2,3 to one column. "
            "Minimize squared error on the four changes. Reply add index gain.\n"
            + "\n".join(lines) + "\nChanges: " + " ".join(map(str, target)) + "\nEdit:")


def patch_rows(rng):
    """Signed readout edits. Also train interventions that protect three other states."""
    for _ in range(600):
        h = rng.integers(0, 5, (1024, 8, 4))
        h[rng.random(h.shape) < .42] = 0
        gains = np.asarray(GAINS)
        y = h[np.arange(len(h)), rng.integers(8, size=len(h))] * rng.choice(gains, (len(h), 1))
        y[512:, :] = 0
        y[512:, 0] = rng.choice(gains, 512) * rng.integers(1, 5, 512)
        loss = ((h[:, :, None] * gains[None, :, None] - y[:, None, None])**2).sum(-1)
        best = loss.min(axis=(1, 2))
        keep = ((loss == best[:, None, None]).sum(axis=(1, 2)) == 1) & (best < (y*y).sum(1))
        for i in np.flatnonzero(keep):
            j, k = divmod(int(loss[i].argmin()), len(gains))
            yield patch_prompt(h[i], y[i]), f"add {j} {gains[k]}", None


def restart_rows(rng, tok, *, answer_flag=0):
    """Teach short contexts, not just the beginning or end of long histories."""
    train, _, _ = wsp.problems()
    obs, _, after = wsp.teacher(train)
    labels = list(sft.tools())
    encoded = [
        np.array(p + [x + answer_flag for x in a], dtype="<u2")
        for p, a in sft.encode(tok, labels)
    ]
    lookup = {tuple(x): i for i, x in enumerate(obs.tolist())}
    by_depth = [torch.where(train.count_nonzero(1) == i)[0].tolist() for i in range(5)]
    follow = [lookup[tuple(row)] for row in after.tolist()]
    for _ in range(600_000):
        i = rng.choice(rng.choice(by_depth))
        turn = [encoded[i]]
        for _ in range(rng.randrange(4)):
            if follow[i] == i:
                break
            i = follow[i]
            turn.append(encoded[i])
        yield np.concatenate(turn)


def fit_calls(stream, budget):
    """The command lengths are too similar to close every gap with a single swap."""
    stream = iter(stream)
    selected = []
    while budget > WIDTH:
        record = next(stream)
        if not 0 < len(record) <= WIDTH:
            raise ValueError("invalid command length")
        selected.append(record)
        budget -= len(record)
    paths = {0: []}
    for record in itertools.islice(stream, 2048):
        for size, tail in list(paths.items()):
            end = size + len(record)
            if end == budget:
                return selected + tail + [record]
            if end < budget and end not in paths:
                paths[end] = tail + [record]
    raise ValueError("cannot pack exact command budget")


def build(args):
    torch.set_num_threads(1)
    tok = sft.tokenizer(args.original / "tokenizer.model")
    qa, _, targets, plan = trials.schedule(args.books, args.qa)
    holdout = base.exclusions(args.dev, args.arc)
    rng = np.random.default_rng(SEED)
    curriculum = [
        ("unique_repairs", base.demonstrations(tok, repairs(rng, holdout, excluded_nets(args.test))), 16_000_000),
        ("short_edits", restart_rows(random.Random(SEED), tok), 16_000_000),
    ]
    if args.tools:
        from edit_policy import demonstrations
        curriculum.append(("tools", base.demonstrations(tok, demonstrations(58391)), 18_000_000))
    else:
        curriculum.append(("readout", base.demonstrations(tok, patch_rows(rng)), 18_000_000))
    selected, report = [], {}
    for name, stream, budget in curriculum:
        docs = fit_calls(stream, budget) if name == "tools" else base.fit(stream, budget)
        tokens = np.concatenate(docs)
        if len(tokens) != budget or tokens.max() >= 8192:
            raise ValueError(name)
        report[name] = {"tokens": budget, "prompts": int((tokens == tok.bos_id()).sum()),
                        "unique_records": len(Counter(x.tobytes() for x in docs))}
        print(name, report[name], flush=True)
        selected.extend(docs)
    groups = trials.reader.group(selected)
    random.Random(SEED).shuffle(groups)
    data = np.full((len(groups), WIDTH), 65535, dtype="<u2")
    for row, group in zip(data, groups, strict=True):
        ids = np.concatenate(group)
        row[:len(ids)] = ids
    if np.count_nonzero(data != 65535) != 50_000_000:
        raise ValueError("wrong overlay length")
    _, slots = base.placements(plan, sorted(targets), (qa != 65535).sum(axis=1),
                               97744 + FIRST_WINDOWS, len(groups), extend=True)
    args.variant = "tools" if args.tools else "editor"
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    trials.write(args, np.sort(slots), data)
    pack.atomic(args.output / "editor.json", pack.canonical(report))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tools", action="store_true", help="replace 18M direct guesses with tool calls")
    for key in ("original", "books", "qa", "output", "test", "dev", "arc"):
        parser.add_argument(key, type=Path)
    build(parser.parse_args())
