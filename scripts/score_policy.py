# SPDX-License-Identifier: Apache-2.0
"""Tool-use evaluation. No repair is committed without a model vote and a numeric check."""

import argparse
import itertools
import json
import random
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import edit_policy as policy
from score_transfer import greedy, support, task


def diagnostic(choose):
    # Shapes and observation counts never generated in the pretraining streams.
    cases = list(
        dict.fromkeys(
            itertools.islice(
                policy.samples(random.Random(12849), range(1100, 1250), range(80, 160)), 1024
            )
        )
    )
    expected, correct = Counter(), Counter()
    for state, action in zip(cases, choose(cases), strict=True):
        label = policy.teacher(state)
        expected[label] += 1
        if action == label:
            correct[label] += 1
    return {
        "total": len(cases),
        "correct": correct.total(),
        "by_command": correct,
        "expected": expected,
    }


def repair(h, y, choose, calls):
    state = policy.State("readout", h.shape[1], len(y), 4, False)
    proposal = None
    for _ in range(3):
        (action,) = choose([state])
        calls[action] += 1
        if action == "accept":
            return proposal
        if state.attempts >= 2 or proposal is not None:
            return None
        if action == "greedy":
            proposal = greedy(h, y, None)
        elif action == "search":
            proposal = support(h, y)
        else:
            return None
        if proposal is not None and not (
            np.isfinite(proposal).all()
            and np.linalg.norm(h @ proposal - y) <= 1e-8 * np.linalg.norm(y)
        ):
            return None
        state = replace(
            state,
            attempts=state.attempts + 1,
            remaining=state.remaining - 1,
            result="matched" if proposal is not None else "miss",
        )
    return None


def evaluate(choose, seed, n):
    rng = np.random.default_rng(seed)
    report = {}
    for name, widths in (("relu", (19, 64)), ("tanh", (24, 96, 128)), ("silu", (32, 128, 96, 256))):
        for changes in (1, 2):
            calls = Counter()
            exact = wrong = aborted = 0
            for _ in range(n):
                (h, residual), grading = task(rng, name, widths, changes)
                touched = np.flatnonzero(np.linalg.norm(residual, axis=0) > 1e-10)
                updates = [repair(h, residual[:, j], choose, calls) for j in touched]
                if any(update is None for update in updates):
                    aborted += 1
                    continue
                bank, weights, target = grading
                patched = weights.copy()
                patched[:, touched] += np.column_stack(updates)
                if np.max(np.abs(bank @ patched - target)) < 1e-7:
                    exact += 1
                else:
                    wrong += 1
            report[f"{name}_{changes}"] = {
                "exact": exact,
                "wrong": wrong,
                "aborted": aborted,
                "calls": calls,
            }
    return report


def unsupported(choose):
    """Three damaged coordinates cannot be repaired by the two-coordinate tools."""
    rng = np.random.default_rng(50319)
    calls = Counter()
    accepted = 0
    for _ in range(96):
        (h, residual), _ = task(rng, "tanh", (24, 96, 128), 3)
        for y in residual.T:
            if np.linalg.norm(y) > 1e-10:
                accepted += int(repair(h, y, choose, calls) is not None)
    return {"calls": calls, "accepted": accepted, "n": 192}


def run(args):
    torch.set_num_threads(2)
    choose = policy.Controller(args.build, args.tokenizer)
    result = {**choose.meta, "diagnostic": diagnostic(choose)}
    print(result, flush=True)
    choose.cache.clear()
    result["seed"] = args.seed
    result["readout"] = evaluate(choose, args.seed, 128)
    result["policy"] = [{"state": vars(s), "tool": a} for s, a in choose.cache.items()]
    result["unsupported"] = unsupported(choose)
    print(result["unsupported"], flush=True)
    print(result["readout"], flush=True)
    with args.report.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build")
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--seed", default=2730011, type=int)
    args = parser.parse_args()
    if args.report.exists():
        parser.error("report already exists")
    run(args)
