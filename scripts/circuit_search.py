# SPDX-License-Identifier: Apache-2.0
"""Compose neural circuits and search with only observable counterexamples."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import revise_machine as rev
from machine_witness import witness


def cascade(parts):
    """The upstream digit replaces the left input; right passes through unchanged."""
    count, depth = parts.shape[:2]
    if not 1 <= depth <= 3 or parts.shape[2:] != (4, 2, 2):
        raise ValueError("expected one to three two-state circuits")
    states = torch.arange(2**depth)
    symbol = torch.arange(4)[None, :, None].expand(count, -1, len(states))
    rows = torch.arange(count)[:, None, None]
    nxt = torch.zeros_like(symbol)
    for i, cell in enumerate(parts.unbind(1)):
        bit, new = cell[rows, symbol, (states >> i) & 1].unbind(-1)
        symbol = 2 * bit + symbol % 2
        nxt |= new << i
    return torch.stack([bit, nxt], -1)


def visible(weights):
    parts = rev.hard(weights.flatten(0, 1)).unflatten(0, weights.shape[:2])
    return cascade(parts)


def locate(downstream, output, right, lengths, answers):
    """Try changing one earlier wire value in the draft, never the teacher.
    A delayed downstream effect can make the true failed step precede the
    observable error. Prefer the latest single intervention that fixes it.
    """
    times = torch.arange(output.shape[1])
    probes = output[:, None] ^ (times[:, None] == times[None, :]).long()
    for cell in downstream.unbind(1):
        symbols = 2 * probes + right[:, None]
        probes = rev.im.traces(cell, torch.stack([symbols // 2, symbols % 2], -1))
    before = times[None] < lengths[:, None]
    ok = ((probes == answers[:, None]) | ~before[:, None]).all(-1) & before
    best = (ok * (times + 1)).amax(1)
    return torch.where(best > 0, best, lengths)


def stage_feedback(parts, inputs, lengths, answers, *, localize=False):
    """Trace a failing *system* example through the draft, not through the target.
    Try changing each stage's final bit. Upstream targets are hypotheses only.
    """
    rows = torch.arange(len(parts))
    symbols = inputs
    observed = []
    for i, cell in enumerate(parts.unbind(1)):
        state = torch.zeros_like(lengths)
        bits = []
        starts = []
        for s in symbols.unbind(1):
            starts.append(state)
            bit, state = cell[rows, s, state].unbind(-1)
            bits.append(bit)
        output = torch.stack(bits, 1)
        at = lengths
        if localize and i < parts.size(1) - 1:
            at = locate(parts[:, i + 1 :], output, symbols % 2, lengths, answers)
        start = (at - 3).clamp_min(0)
        window = symbols[rows[:, None], start[:, None] + torch.arange(3)]
        target = 1 - 2 * output[rows, at - 1]
        if i == parts.size(1) - 1:
            target = answers[rows, lengths - 1] * 2 - 1
        initial = torch.stack(starts, 1)[rows, start]
        observed.append(rev.evidence(cell, window, at.clamp_max(3), target, initial=initial))
        symbols = 2 * output + symbols % 2
    return torch.stack(observed, 1)


def alternatives(repair, draft, x, lengths, y, noise, device, *, localize=False):
    """One neural revision per proposal. Do not expose the reference circuit."""
    parts = rev.hard(draft.flatten(0, 1)).unflatten(0, draft.shape[:2])
    obs = stage_feedback(parts, x, lengths, y, localize=localize)
    stages = torch.arange(noise.size(1)) % draft.size(1)
    features = obs[:, stages].flatten(0, 1)
    writes = torch.cat(
        [
            repair(f.to(device), n.to(device)).cpu()
            for f, n in zip(features.split(512), noise.flatten(0, 1).split(512), strict=True)
        ]
    )
    candidates = draft[:, None].expand(-1, len(stages), -1, -1).clone()
    candidates[:, torch.arange(len(stages)), stages] = writes.view(len(parts), len(stages), -1)
    return candidates


def replay(tables, x, y, lengths):
    """Count errors on every visible digit, re-starting at state zero per trace."""
    rows = torch.arange(len(tables))[:, None, None]
    candidate = torch.arange(tables.size(1))[None, :, None]
    state = torch.zeros((*tables.shape[:2], x.shape[1]), dtype=torch.long)
    errors = torch.zeros_like(state)
    for i in range(int(lengths.max())):
        digit, state = tables[rows, candidate, x[:, None, :, i], state].unbind(-1)
        errors += (digit != y[:, None, :, i]) & (i < lengths[:, None])
    return errors


def choose(errors, penalty=None):
    # Prefer solving more complete traces, then fewer wrong digits. Ties prefer
    # the first proposal. Including the incumbent bounds aggregate loss, not
    # the error on each individual trace.
    scale = errors.sum(-1).amax(1, keepdim=True) + 1
    loss = (errors > 0).sum(-1) * scale + errors.sum(-1)
    if penalty is None:
        return loss.argmin(1)
    return penalty.masked_fill(loss != loss.amin(1, True), float("inf")).argmin(1)


def confidence_cost(original, pool):
    """Break ties against changing high-margin decisions of the initial circuit."""
    initial = rev.im.m.transition(original.flatten(0, 1)).reshape(len(pool), 1, -1)
    actual = rev.im.m.transition(pool.flatten(0, 2)).reshape(len(pool), pool.size(1), -1)
    return (initial.abs() * ((actual >= 0) != (initial >= 0))).sum(-1)


def failures(candidates, targets):
    """Return only the first visible discrepancy, not a reference state or edge."""
    if targets.ndim == 2:
        if targets.shape != (len(candidates), 84) or candidates.size(2) != 2:
            raise ValueError("three-bit examples verify two-state programs only")
        # Preserve the original CLI's example-only contract. No reference
        # weights or transition table are needed to replay a failing trace.
        x, lens, _ = rev.feedback(candidates, targets)
        result = []
        for path, length, labels in zip(x.tolist(), lens.tolist(), targets.tolist(), strict=True):
            if not length:
                result.append(None)
                continue
            node = 0
            answers = []
            for symbol in path[:length]:
                node = 4 * node + symbol + 1
                answers.append(int(labels[node - 1] > 0))
            result.append((tuple(path[:length]), tuple(answers)))
        return result
    return [witness(a, b) for a, b in zip(candidates.tolist(), targets.tolist(), strict=True)]


@torch.no_grad()
def run(
    draft,
    targets,
    propose,
    render,
    device,
    *,
    history,
    rounds=8,
    width=6,
    seed=550924,
    confidence=False,
):
    if not 0 <= rounds <= 16 or not draft.size(1) <= width <= 16:
        raise ValueError("invalid search budget")
    count = len(draft)
    # Two machines with at most S states each differ by depth 2*S-1, if at all.
    limit = 3 if targets.ndim == 2 else max(3, targets.size(2) + render(draft[:1]).size(2) - 1)
    x = torch.zeros(count, rounds, limit, dtype=torch.long)
    y = torch.zeros_like(x)
    lengths = torch.zeros(count, rounds, dtype=torch.long)
    weights = draft.clone()
    solved = torch.zeros(count, dtype=torch.bool)
    rng = torch.Generator().manual_seed(seed)
    curve = []
    for t in range(rounds + 1):
        ids = (~solved).nonzero().flatten()
        checks = failures(render(weights[ids]), targets[ids])
        active = []
        for i, check in zip(ids.tolist(), checks, strict=True):
            if check is None:
                solved[i] = True
            elif t < rounds:
                path, answer = check
                lengths[i, t] = len(path)
                x[i, t, : len(path)] = torch.tensor(path)
                y[i, t, : len(answer)] = torch.tensor(answer)
                active.append(i)
        row = {"exact": int(solved.sum())}
        curve.append(row)
        if not active:
            break
        ids = torch.tensor(active)
        if width == 1:
            noise = rev.jitter(count, t, rng)[ids, None]
        else:
            noise = torch.randn(count, width, 8, 2, generator=rng)[ids]
            noise *= torch.linspace(0.12, 0.95, width)[None, :, None, None]
            # Each component gets one deterministic proposal and noisy alternatives.
            noise[:, : draft.size(1)] = 0
        proposals = propose(weights[ids], x[ids, t], lengths[ids, t], y[ids, t], noise, device)
        pool = torch.cat([proposals, weights[ids, None]], 1)
        tables = render(pool.flatten(0, 1)).unflatten(0, pool.shape[:2])
        errors = replay(tables, x[ids, : t + 1], y[ids, : t + 1], lengths[ids, : t + 1])
        penalty = confidence_cost(draft[ids], pool) if confidence else None
        picked = choose(errors if history else errors[:, :, -1:], penalty)
        ix = torch.arange(len(ids))
        weights[ids] = pool[ix, picked]
        selected = errors[ix, picked]
        row["chose_incumbent"] = int((picked == width).sum())
        row["regressed"] = int(((selected > 0) & (errors[:, -1] == 0)).any(1).sum())
    return (
        weights,
        solved,
        {"curve": curve, "mask": hex(int("".join(str(int(v)) for v in solved), 2))},
    )
