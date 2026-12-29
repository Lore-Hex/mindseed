# SPDX-License-Identifier: Apache-2.0
"""Blind, gradient-free repair of previously unseen networks, with tool ablations."""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np


def ranker():
    """Learn a column scorer on independent 24-column matrices, never evaluation nets."""
    import torch
    from torch import nn

    torch.manual_seed(3554)
    net = nn.Sequential(
        nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 32, bias=False), nn.SiLU(), nn.Linear(32, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.006)
    for _ in range(400):
        x = torch.randn(24, 24, 16)
        correct = torch.randint(24, (24,))
        signal = x[torch.arange(24), correct] + torch.rand(24, 1) * torch.randn(24, 16)
        sign = torch.randint(2, (24,)) * 2 - 1
        y = signal * sign[:, None]
        xy = torch.stack((x, y[:, None].expand_as(x)), -1)
        xy = (xy - xy.mean(2, keepdim=True)) / xy.std(2, keepdim=True)
        scores = net(xy).squeeze(-1).mean(2)
        loss = nn.functional.cross_entropy(
            torch.cat((scores, -scores), 1), correct + 24 * (sign < 0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval().requires_grad_(False)


def greedy(h, y, net):
    """Select at most twice, fit only the selected columns. No search or retries."""
    import torch

    if np.linalg.norm(y) < 1e-10:
        return np.zeros(h.shape[1])
    x = h - h.mean(0)
    r = y - y.mean()
    chosen = []
    for _ in range(2):
        if r.std() < 1e-10:
            return None
        scaled = x / np.maximum(x.std(0, ddof=1), 1e-10)
        if net is None:
            scores = scaled.T @ r
        else:
            pair = np.stack([scaled.T, np.broadcast_to(r / r.std(ddof=1), scaled.T.shape)], -1)
            scores = net(torch.tensor(pair, dtype=torch.float32)).mean(1).flatten().numpy()
        scores = np.abs(scores)
        scores[chosen] = -1
        col = int(scores.argmax())
        chosen.append(col)
        coefficients = np.linalg.lstsq(h[:, chosen], y, rcond=None)[0]
        if np.linalg.norm(h[:, chosen] @ coefficients - y) < 1e-8 * np.linalg.norm(y):
            result = np.zeros(h.shape[1])
            result[chosen] = coefficients
            return result
        # Remove the selected direction from the remaining observations.
        direction = x[:, col] / max(np.linalg.norm(x[:, col]), 1e-10)
        x = x - np.outer(direction, direction @ x)
        r = r - direction * (direction @ r)
    return None


def support(h, y, first=None):
    """Recover a unique one- or two-coordinate update. Never pick between tied fits."""
    norm = np.linalg.norm(y)
    if norm < 1e-10:
        return np.zeros(h.shape[1])
    lengths = np.linalg.norm(h, axis=0)
    if np.any(lengths < 1e-10):
        return None  # invisible changes could be hidden on the calibration inputs
    x = h / lengths
    c = x.T @ (y / norm)
    singles = np.flatnonzero(np.abs(c) > 1 - 1e-10)
    # Each pair's projection energy can be computed from its 2x2 Gram matrix.
    i, j = np.triu_indices(len(c), 1)
    if first is not None:
        keep = (i == first) | (j == first)
        i, j = i[keep], j[keep]
        singles = singles[singles == first]
    r = (x.T @ x)[i, j]
    det = 1 - r * r
    safe = det > 1e-8
    energy = c[i] ** 2 + c[j] ** 2 - 2 * r * c[i] * c[j]
    fits = safe & (energy >= (1 - 1e-10) * det)
    choices = [(k,) for k in singles]
    choices.extend(zip(i[fits], j[fits]))
    solutions = {}
    for cols in choices:
        sub = h[:, cols]
        coefficients = np.linalg.lstsq(sub, y, rcond=None)[0]
        if np.linalg.norm(sub @ coefficients - y) <= norm * 1e-8:
            key = tuple(k for k, b in zip(cols, coefficients) if abs(b) * lengths[k] > norm * 1e-8)
            if first is not None and first not in key:
                continue
            delta = np.zeros(len(c))
            delta[list(cols)] = coefficients
            solutions[key] = delta
            if len(solutions) > 1:
                return None
    return next(iter(solutions.values()), None)


def task(rng, activation, widths, changes):
    """Return calibration and grading data separately; do not resample hard cases."""
    x = rng.normal(size=(96, widths[0]))
    x[32:] *= 2
    for n, m in itertools.pairwise(widths):
        x = x @ rng.normal(size=(n, m)) / np.sqrt(n)
        if activation == "relu":
            x = np.maximum(x, 0)
        elif activation == "tanh":
            x = np.tanh(x)
        else:
            x = x / (1 + np.exp(-x))
    readout = rng.normal(size=(x.shape[1], 8))
    target = x @ readout
    for output in rng.choice(8, 2, replace=False):
        cols = rng.choice(len(readout), changes, replace=False)
        readout[cols, output] += rng.uniform(0.2, 3, changes) * rng.choice([-1, 1], changes)
    return (x[:32], target[:32] - x[:32] @ readout), (x[32:], readout, target[32:])


def shortlist(h, y, rng):
    # The frozen model understands eight integer-valued columns and four probes.
    # The tool, not the model, retrieves likely columns and estimates real gains.
    c = np.abs(h.T @ y) / np.maximum(np.linalg.norm(h, axis=0), 1e-12)
    cols = rng.permutation(c.argsort()[-8:])
    rows = np.abs(y).argsort()[-4:]
    scale = 4 / max(np.abs(h[rows][:, cols]).max(), 1e-10)
    features = np.rint(scale * h[rows][:, cols].T).astype(int)
    residual = np.rint(y[rows] * (6 / np.abs(y[rows]).max())).astype(int)
    return cols, (features, residual), int(c.argmax())


def evaluate(model, tok, n, seed):
    import score_editor as editor

    net = ranker()
    rng = np.random.default_rng(seed)
    proposal_rng = np.random.default_rng(seed + 1)
    results = {}
    for name, widths in (("relu", (19, 64)), ("tanh", (24, 96, 128)), ("silu", (32, 128, 96, 256))):
        for changes in (1, 2):
            cases = [task(rng, name, widths, changes) for _ in range(n)]
            jobs = []
            for index, ((h, residual), _) in enumerate(cases):
                for out, y in enumerate(residual.T):
                    if np.linalg.norm(y) > 1e-10:
                        jobs.append((index, out, *shortlist(h, y, proposal_rng)))
            proposals = editor.candidates(model, tok, [row[3] for row in jobs], seed)
            record = {"networks": n, "affected_outputs": len(jobs)}
            for method in (
                "random",
                "model",
                "arithmetic",
                "correlation",
                "full_search",
                "greedy_correlation",
                "greedy_learned",
            ):
                patched = [w.copy() for _, (_, w, _) in cases]
                aborted = set()
                for k, (idx, out, cols, _, best) in enumerate(jobs):
                    h, residual = cases[idx][0]
                    if method.startswith("greedy_"):
                        delta = greedy(
                            h, residual[:, out], net if method == "greedy_learned" else None
                        )
                    else:
                        if method in proposals:
                            reply = proposals[method][k]
                            if reply is None:
                                aborted.add(idx)
                                continue
                            first = int(cols[reply[0]])
                        else:
                            first = best if method == "correlation" else None
                        delta = support(h, residual[:, out], first)
                    if delta is None:
                        aborted.add(idx)
                    else:
                        patched[idx][:, out] += delta
                exact = wrong = 0
                for idx, ((_, residual), (bank, w, target)) in enumerate(cases):
                    if idx in aborted:
                        continue  # never commit a partial network edit
                    protected = np.linalg.norm(residual, axis=0) < 1e-10
                    if not np.array_equal(patched[idx][:, protected], w[:, protected]):
                        raise ValueError("protected output changed")
                    if np.max(np.abs(bank @ patched[idx] - target)) < 1e-7:
                        exact += 1
                    else:
                        wrong += 1
                record[method] = {"exact": exact, "abstained": len(aborted), "wrong": wrong}
            results[f"{name}_{changes}"] = record
            print(name, changes, record, flush=True)
    return results


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import score_editor as editor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=811063)
    parser.add_argument("--count", type=int, default=64)
    args = parser.parse_args()
    if args.report.exists() or not 1 <= args.count <= 256:
        parser.error("use a new report path and 1..256 networks per condition")
    editor.torch.set_num_threads(2)
    cache = editor.local.cache_dir()
    path, plan = editor.local.checked_build(cache, editor.local.resolve_id(cache, args.build))
    name = plan["recipe"].removeprefix("public-ablation-v1:")
    if (
        plan["profile"] != "ms-50m"
        or plan["quant"] != "Q8_0"
        or name not in ("format-editor", "format-tools")
        or plan["root"] != editor.gpu.public_root(name)
    ):
        raise ValueError("expected the public MS-50M editor")
    model = editor.sft.score_classroom.load_q8(path).to("mps").eval()
    report = {
        "build": args.build,
        "sha256": editor.local.file_hash(path),
        "seed": args.seed,
        "results": evaluate(model, editor.sft.tokenizer(args.tokenizer), args.count, args.seed),
    }
    with args.report.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
