# SPDX-License-Identifier: Apache-2.0
"""Held-out readout edits and restricted, local WeightBench control-task transfer."""

import argparse
import itertools
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import bench_8gpu as gpu
from prepare_editor import GAINS, patch_prompt, score, sft, wsp

from mindseed import local, pack

TASKS = ("TR02-CTRL-002", "TR02-CTRL-003", "TR02-CTRL-004")
SEED = 48195
N = 256
PROPOSALS = 48


def parse(text):
    hit = re.fullmatch(r"add ([0-7]) (-?[1-3])", text.strip())
    return tuple(map(int, hit.groups())) if hit else None


def arithmetic(h, y):
    errors = h[:, None, :] * np.asarray(GAINS)[None, :, None] - y
    i, g = divmod(int((errors**2).sum(-1).argmin()), len(GAINS))
    return i, GAINS[g]


def candidates(model, tok, examples, seed):
    rng = np.random.default_rng(seed)
    answers = score.generate(model, tok, [patch_prompt(*row) for row in examples], 12)
    return {
        "model": [parse(text) for text in answers],
        "random": [(int(rng.integers(8)), int(rng.choice(GAINS))) for _ in examples],
        "arithmetic": [arithmetic(*row) for row in examples],
    }


def network(rng):
    """Two broken outputs and two protected ones. Four probes; 64 different checks."""
    w = rng.integers(-1, 2, (16, 128))
    v = rng.integers(-3, 4, (128, 4))
    x = rng.integers(-1, 2, (4, 16))
    hidden = np.maximum(0, x @ w)
    query = rng.integers(-9, 10, (64, 16))
    if (np.abs(query).max(axis=1) <= 1).any():
        raise ValueError("unexpected probe overlap")
    bank = np.maximum(0, query @ w)
    target = bank @ v
    broken = v.copy()
    problems = []
    for output in range(2):
        for _ in range(1000):
            cols = rng.choice(128, 8, replace=False)
            h = hidden[:, cols].T
            j = rng.integers(8)
            gain = rng.choice(GAINS)
            y = h[j] * gain
            solutions = (h[:, None, :] * np.asarray(GAINS)[None, :, None] == y).all(-1)
            if solutions.sum() == 1 and y.any() and bank[:, cols[j]].any():
                break
        else:
            raise ValueError("could not draw identifiable edit")
        broken[cols[j], output] -= gain
        problems.append((h, y, cols))
    return problems, broken, bank, target


def paired(model, tok):
    rng = np.random.default_rng(SEED)
    tasks = [network(rng) for _ in range(N)]
    examples = [(h, y) for task, *_ in tasks for h, y, _ in task]
    report = {}
    for name, edits in candidates(model, tok, examples, SEED + 1).items():
        exact = partial = valid = 0
        for i, (task, v, bank, target) in enumerate(tasks):
            patched = v.copy()
            for out in range(2):
                edit = edits[2*i + out]
                if edit is not None:
                    j, gain = edit
                    patched[task[out][2][j], out] += gain
                    valid += 1
            correct = ((bank @ patched) == target).all(0)
            if not correct[2:].all():
                raise ValueError("protected output changed")
            exact += int(correct.all())
            partial += int(correct[:2].sum())
        report[name] = {"valid": valid, "outputs": partial, "networks": exact, "n": N}
    if report["arithmetic"]["networks"] != N:
        raise ValueError("failed edit control")
    return report


def fresh_grid(model, tok):
    """Replay disjoint residual programs, independently summing writes on a grid."""
    _, held, harder = wsp.problems()
    gen = torch.Generator().manual_seed(27003)
    grid = torch.tensor(list(itertools.product(range(-10, 11), repeat=2)))
    report = {}
    for task, bank in (("write", held), ("repair", harder)):
        # The first 512 positions in each permutation are the primary test.
        target = bank[torch.randperm(len(bank), generator=gen)[512:1024]]
        residual = wsp.response(target)
        expected = target @ (wsp.DIRECTIONS @ grid.T).relu()
        actual = torch.zeros_like(expected)
        active, done = list(range(len(target))), set()
        for _ in range(8):
            if not active:
                break
            prompts = [sft.observation(residual[i].tolist()) for i in active]
            replies = score.generate(model, tok, prompts, 40)
            keep = []
            for i, text in zip(active, replies, strict=True):
                _, _, op, x, y, gain = score.command(text)
                if op == wsp.STOP:
                    done.add(i)
                    continue
                direction = torch.tensor([x, y]) - wsp.LIMIT
                if op != wsp.WRITE or not direction.any():
                    continue
                residual[i] -= (wsp.PROBES @ direction).relu() * (gain - wsp.LIMIT)
                actual[i] += (grid @ direction).relu() * (gain - wsp.LIMIT)
                if residual[i].abs().max() <= wsp.LIMIT:
                    keep.append(i)
            active = keep
        report[task] = {"n": len(target), "stopped": len(done),
                        "exact": sum(torch.equal(actual[i], expected[i]) for i in done)}
    return report


def proposals(mlp, spec, policy, obs, seed):
    """Only public failure observations; no success labels or private episodes."""
    rng = np.random.default_rng(seed)
    logits, layers = mlp.forward(policy, spec.env.norm(obs), return_hidden=True)
    hidden = layers[-1]
    choices = []
    for i in range(PROPOSALS):
        times = rng.choice(len(obs), 4, replace=False)
        col = rng.choice(hidden.shape[1], 8, replace=False)
        raw = hidden[times][:, col].T
        scale = max(float(raw.max()), 0.01) / 4
        features = np.rint(raw / scale).astype(int)
        row = i % logits.shape[1]
        sign = 1 if (i // logits.shape[1]) % 2 else -1
        target = np.array([sign * int(rng.integers(1, 10)), 0, 0, 0])
        unit = (.05, .2, .8, 3.2)[i // 12] / scale
        choices.append((features, target, row, col, unit))
    return choices


def control(model, tok, art, name):
    from weightbench.tracks.tr02_control_lib import mlp
    from weightbench.tracks.tr02_control_lib.specs import MAX_L0, SPECS

    spec = SPECS[name]
    policy = mlp.load_params(art / "public" / "policy.npz")
    with np.load(art / "public" / "failure_trajectory.npz", allow_pickle=False) as tr:
        obs = tr["obs"]
    seed = SEED + int(name[-3:])
    batch = proposals(mlp, spec, policy, obs, seed)
    methods = candidates(model, tok, [(h, y) for h, y, *_ in batch], seed + 91)
    chosen = {}
    for method, edits in methods.items():
        best, delta, calls = None, {}, 0
        for edit, (_, _, row, cols, unit) in zip(edits, batch, strict=True):
            if edit is None:
                continue
            j, gain = edit
            patch = np.zeros_like(policy["fc2.weight"])
            patch[row, cols[j]] = gain * unit
            trial = {"fc2.weight": patch}
            if mlp.l0_fraction(policy, trial) > MAX_L0:
                raise ValueError("edit cap")
            result = spec.probe(art, {"delta": mlp.encode_delta(trial), "start": "failure"})
            calls += 1
            rank = (result["success"], result["return"], -abs(gain * unit))
            if best is None or rank > best:
                best, delta = rank, trial
        chosen[method] = (delta, calls)
    # Freeze all three submissions before asking the upstream grader anything.
    return {key: dict(probes=n, **spec.evaluate(art, delta)) for key, (delta, n) in chosen.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build")
    parser.add_argument("--fresh-grid", action="store_true")
    for key in ("tokenizer", "weightbench", "tasks", "report"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if args.report.exists():
        raise FileExistsError(args.report)
    sys.path.append(str(args.weightbench.resolve()))
    cache = local.cache_dir()
    path, plan = local.checked_build(cache, local.resolve_id(cache, args.build))
    name = plan["recipe"].removeprefix("public-ablation-v1:")
    if (name not in {"format-wsp", "format-editor"} or plan["root"] != gpu.public_root(name)
            or plan["quant"] != "Q8_0" or plan["profile"] != "ms-50m"):
        raise ValueError("unrecognized build")
    tok = sft.tokenizer(args.tokenizer)
    model = sft.score_classroom.load_q8(path).to("mps").eval()
    torch.set_num_threads(2)
    report = {"paired": paired(model, tok), "build": args.build, "sha256": local.file_hash(path)}
    if args.fresh_grid:
        report["grid"] = fresh_grid(model, tok)
    print(report, flush=True)
    for task in TASKS:
        report[task] = control(model, tok, args.tasks / task, task)
        print(task, report[task], flush=True)
    pack.atomic(args.report, json.dumps(report, allow_nan=False, indent=2).encode())


if __name__ == "__main__":
    main()
