# SPDX-License-Identifier: Apache-2.0
"""Paired draft / counterexample / blind retry evaluation for the MS-100M programmer."""

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import revise_machine as rev
from machine_witness import witness
from revise_machine import im, spec


def inspect(candidates, references):
    checks = [witness(a, b) for a, b in zip(candidates.tolist(), references.tolist(), strict=True)]
    x = torch.zeros(len(checks), 3, dtype=torch.long)
    lens = torch.zeros(len(checks), dtype=torch.long)
    y = torch.zeros(len(checks))
    for i, check in enumerate(checks):
        if check is not None:
            symbols, answers = check
            lens[i] = len(symbols)
            x[i, : len(symbols)] = torch.tensor(symbols)
            y[i] = 2 * answers[-1] - 1
    return x, lens, y


def passed(circuits, x, lens, y):
    digits = im.traces(circuits, torch.stack([x // 2, x % 2], -1)[:, None])[:, 0]
    return digits[torch.arange(len(lens)), lens - 1] * 2 - 1 == y


def bitstring(t):
    return "".join(str(int(x)) for x in t.tolist())


@torch.no_grad()
def run_loop(repair, drafts, oracle, device, rounds=8, *, blind=False):
    rng = torch.Generator().manual_seed(550924)
    current = drafts.clone()
    alive = torch.arange(len(drafts))
    solved = torch.zeros(len(drafts), dtype=torch.bool)
    curves = []
    previous = None
    for step in range(rounds + 1):
        x, lens, y = inspect(current, oracle[alive])
        exact = lens == 0
        solved[alive[exact]] = True
        row = {"exact": int(solved.sum()), "depth": [int((lens == j).sum()) for j in (1, 2, 3)]}
        if previous is not None:
            row["fixed_witness"] = int(passed(current, *previous).sum())
        curves.append(row)
        if step == rounds or bool(exact.all()):
            break
        alive = alive[~exact]
        current = current[~exact]
        previous = (x[~exact], lens[~exact], y[~exact])
        if blind:
            signals = rev.evidence(current, *(torch.zeros_like(t) for t in previous))
        else:
            signals = rev.evidence(current, *previous)
        # Matched per-task randomness in both arms; don't rerun verified programs.
        noise = rev.jitter(len(drafts), step, rng)[alive]
        current = torch.cat(
            [
                rev.hard(repair(batch.to(device), jitter.to(device)))
                for batch, jitter in zip(signals.split(256), noise.split(256), strict=True)
            ]
        )
    return {"curve": curves, "bits": bitstring(solved)}


def outside_sentence(symbol, flag, digit, nxt):
    """Independent test grammar contributed by Neon after training was specified."""
    switches = (
        "both switches are off",
        "only the right switch is on",
        "only the left switch is on",
        "both switches are on",
    )[symbol]
    current = ("down", "up")[flag]
    out = ("zero", "one")[digit]
    if nxt == flag:
        move = "keep the flag up" if nxt else "keep the flag down"
    else:
        move = "raise the flag" if nxt else "lower the flag"
    return f"Print {out} and {move} whenever the flag is {current} and {switches}."


def outside():
    return [outside_sentence(*a) for a in itertools.product(range(4), range(2), range(2), range(2))]


@torch.no_grad()
def make_drafts(args, core, tables):
    trace = rev.restore(im.Inducer(core).to(args.device), args.initial, args.build, "trace")
    drafts = {
        "trace": torch.cat(
            [rev.hard(trace(d.to(args.device))) for d in im.demonstrations(tables).split(256)]
        )
    }
    if args.english:
        model, varied = rev.load_language(core, args.english, args.build, args.device)
        lines = spec.clauses()
        styles = [("english", None), ("recombined", 3), ("action_first", 4)]
        if args.outside:
            styles.extend([("single_style", 0), ("neon", len(lines) // 32)])
            lines += outside()
        encoded = spec.encode(
            core, spec.tokenizer(args.tokenizer), lines, args.device, lexical=varied
        )
        for name, style in styles:
            rng = torch.Generator().manual_seed(1871)
            docs = spec.documents(tables, style, rng)
            if name in ("single_style", "neon"):
                docs = docs.sort(1).values[:, torch.randperm(8, generator=rng)]
            drafts[name] = torch.cat(
                [rev.hard(model(encoded[d.to(args.device)])) for d in docs.split(256)]
            )
    return drafts


def minimal_pairs(test):
    # Change only the next-flag instruction for symbol 3 in the raised state.
    def key(t):
        return tuple(t.flatten().tolist())

    lookup = {key(t): i for i, t in enumerate(test)}
    pairs = []
    for i, t in enumerate(test):
        other = t.clone()
        other[3, 1, 1] ^= 1
        j = lookup.get(key(other))
        if j is not None and i < j:
            pairs.append([i, j])
    return torch.tensor(pairs)


def report(args):
    torch.set_num_threads(4)
    base, meta = im.m.load_core(args.build, args.tokenizer, args.device)
    train, test, named = im.split(True)
    # The validation mode never reads the held-out tasks into the writers.
    if args.development:
        test = train[:2048]
        named = named[:0]
    tables = torch.cat([test, named])
    pairs = minimal_pairs(test)
    drafts = make_drafts(args, base.core, tables)
    if args.wrong_spec:
        if "english" not in drafts:
            raise ValueError("expected English writer for wrong-spec control")
        # Every task receives a draft compiled from another held-out task.
        # Keep the clean initial circuit distribution and verifier budget.
        drafts = {"wrong_spec": drafts["english"][: len(test)].roll(1, 0)}
        named = named[:0]
    repair = rev.load_repair(base.core, args.repair, args.build, args.device)
    result = {
        "source": meta,
        "development": args.development,
        "rounds": args.rounds,
        "test": len(test),
        "pairs": len(pairs),
        "scores": {},
    }
    for name, draft in drafts.items():
        start = time.monotonic()
        row = {}
        baseline = torch.tensor(
            [im.same(a, b) for a, b in zip(draft[: len(test)].tolist(), test.tolist(), strict=True)]
        )
        row["draft"] = bitstring(baseline)
        if len(pairs):
            row["draft_pairs"] = int(baseline[pairs].all(1).sum())
        for arm in ("feedback", "blind"):
            out = run_loop(
                repair, draft[: len(test)], test, args.device, args.rounds, blind=arm == "blind"
            )
            assert out["curve"][0]["exact"] == int(baseline.sum())
            if len(pairs):
                ok = torch.tensor([v == "1" for v in out["bits"]])
                out["pairs"] = int(ok[pairs].all(1).sum())
            row[arm] = out
            print(name, arm, [c["exact"] for c in out["curve"]], flush=True)
        if len(named):
            out = run_loop(repair, draft[len(test) :], named, args.device, args.rounds)
            row["named"] = {
                k: [im.same(a, b), v == "1"]
                for k, a, b, v in zip(
                    im.NAMED, draft[len(test) :].tolist(), named.tolist(), out["bits"], strict=True
                )
            }
        row["seconds"] = time.monotonic() - start
        result["scores"][name] = row
    with args.report.open("x") as f:
        json.dump(result, f, allow_nan=False)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
    p.add_argument("--initial", type=Path, required=True)
    p.add_argument("--english", type=Path)
    p.add_argument("--repair", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--development", action="store_true")
    p.add_argument("--outside", action="store_true")
    p.add_argument("--wrong-spec", action="store_true")
    args = p.parse_args()
    if not 1 <= args.rounds <= 16 or args.report.exists():
        p.error("need fresh report path and 1-16 retries")
    report(args)
