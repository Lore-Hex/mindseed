# SPDX-License-Identifier: Apache-2.0
"""Offline weight-programming microbenchmark. No API, pretrained model or Python execution tool."""

import argparse
import itertools
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import compiler_bench as bench

from mindseed.train import Decoder

# One writable two-input slice of a 16 -> 64 -> 1 network. The only change
# allowed is adding one ReLU neuron with two signed weights and a signed gain.
DIRECTIONS = torch.tensor([[1, 1], [1, -1], [1, 0], [-1, 0], [0, 1], [0, -1]])
PROBES = torch.tensor([[1, 0], [-1, 0], [0, 1], [0, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]])
LIMIT = 12
WRITE, STOP = 2 * LIMIT + 1, 2 * LIMIT + 2
REPLY = STOP + 1
VOCAB = REPLY + 1
OUTPUT = 6


def problems():
    """Withhold every fifth four-term program and all five/six-term ones."""
    coeff = torch.tensor(list(itertools.product(range(-3, 4), repeat=6)))
    terms = coeff.count_nonzero(1)
    four = coeff[terms == 4]
    held = torch.arange(len(four)) % 5 == 0
    return torch.cat([coeff[terms < 4], four[~held]]), four[held], coeff[terms > 4]


def response(coeff, points=PROBES):
    return coeff @ (DIRECTIONS @ points.T).relu()


def teacher(coeff):
    """Label and verify one transition. Never called by the learned policy."""
    before = response(coeff)
    idx = (coeff != 0).long().argmax(1)
    gain = coeff.gather(1, idx[:, None])
    direction = DIRECTIONS[idx] * (gain != 0)
    call = torch.where(gain == 0, STOP, WRITE)
    # Two verifiable intermediate targets: the interaction coefficients.
    prefix = coeff[:, :2] + LIMIT
    answer = torch.cat([prefix, call, direction + LIMIT, gain + LIMIT], dim=1)
    after = before - gain * (direction @ PROBES.T).relu()
    remaining = coeff.clone().scatter_(1, idx[:, None], 0)
    if not torch.equal(after, response(remaining)) or not torch.equal(
        before[:, :1] + before[:, [3, 2]] - before[:, 4:6], coeff[:, :2]
    ):
        raise ValueError("inconsistent training transition")
    return before, answer, after


def export_data(path, before, answer, after):
    with path.open("x", encoding="utf-8") as fp:
        for obs, target, result in zip(
            before.tolist(), answer.tolist(), after.tolist(), strict=True
        ):
            u, v, op, a, b, gain = target
            row = {
                "probe_residual": obs,
                "mixed_coefficients": [u - LIMIT, v - LIMIT],
                "tool": "stop" if op == STOP else "write_relu",
                "args": [] if op == STOP else [a - LIMIT, b - LIMIT, gain - LIMIT],
                "next_residual": result,
            }
            print(json.dumps(row, separators=(",", ":")), file=fp)


def prompt(obs):
    # An all-zero observation followed by two zero outputs would otherwise be
    # a constant token sequence. RoPE alone cannot count identical values.
    return F.pad(obs + LIMIT, (0, 1), value=REPLY)


def fit(net, data, depth, steps, device):
    before, answer, _ = data
    # Balance depths, including STOP (only one distinct all-zero observation).
    weights = depth.bincount()[depth].float().reciprocal()
    draws = torch.multinomial(weights, steps * 128, replacement=True).view(steps, 128).to(device)
    stream = torch.cat([prompt(before), answer], 1).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    for i in range(steps):
        rows = stream.index_select(0, draws[i])
        logits = net(rows[:, :-1])[:, -OUTPUT:]
        loss = F.cross_entropy(logits.flatten(0, 1), rows[:, -OUTPUT:].flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.param_groups[0]["lr"] = 0.001 * (0.55 + 0.45 * math.cos(math.pi * i / steps))
        opt.step()
    if not math.isfinite(loss.item()):
        raise ValueError("nonfinite loss")


@torch.no_grad()
def decode(net, residual):
    # Unconstrained greedy generation. Invalid commands are scored as failures.
    tokens = prompt(residual)
    for _ in range(OUTPUT):
        word = net(tokens)[:, -1].argmax(1, keepdim=True)
        tokens = torch.cat([tokens, word], dim=1)
    return tokens[:, -OUTPUT:]


def write(params, slot, direction, gain):
    """Write actual input and output weights in compiler_bench.child layout."""
    params[:, slot] = direction[:, 0]
    params[:, bench.HIDDEN + slot] = direction[:, 1]
    params[:, (bench.BITS + 1) * bench.HIDDEN + slot] = gain


def rollout(policy, initial, wanted, *, rounds=8, stale=False, indexed=False):
    """The writer sees only probe residuals. No target weights or test queries."""
    params = initial.clone()
    queries = F.pad(PROBES.float(), (0, bench.BITS - 2)).expand(len(params), -1, -1)
    finished = torch.zeros(len(params), dtype=torch.bool)
    failed = torch.zeros_like(finished)
    writes = torch.zeros_like(finished, dtype=torch.long)
    for turn in range(rounds):
        residual = wanted - bench.child(params, queries)
        if turn == 0:
            start = residual.clone()
        obs = start if stale else residual
        active = ~(finished | failed)
        failed |= active & (obs.abs() > LIMIT).any(1)
        ids = (~(finished | failed)).nonzero().flatten()
        if not len(ids):
            break
        current = obs[ids].long()
        actions = policy(current, ids) if indexed else policy(current)
        op = actions[:, 2]
        direction = actions[:, 3:5] - LIMIT
        gain = actions[:, 5] - LIMIT
        valid = (
            (direction.abs() <= 1).all(1)
            & direction.any(1)
            & (gain.abs() <= 3)
            & (gain != 0)
            & (op == WRITE)
        )
        finished[ids[op == STOP]] = True
        failed[ids[~valid & (op != STOP)]] = True
        edit = ids[valid]
        patch = params[edit]
        write(patch, bench.HIDDEN - 1 - turn, direction[valid], gain[valid])
        params[edit] = patch
        writes[edit] += 1
    return params, finished & ~failed, writes


@torch.inference_mode()
def evaluate(policy, coeff, seed, *, repair=False, stale=False, indexed=False):
    n = len(coeff)
    gen = torch.Generator().manual_seed(seed)
    # All dimensions vary. Never show this bank to either the writer or tools.
    q = torch.randint(-9, 10, (n, 64, bench.BITS), generator=gen).float()
    # Hold out the entire unit square, even on the two editable inputs.
    inside = q[:, :, :2].abs().amax(2) <= 1
    q[:, :, 0].masked_fill_(inside, 3)
    delta = ((q[:, :, :2] @ DIRECTIONS.float().T).relu() * coeff[:, None]).sum(-1)
    base = torch.zeros(n, bench.PARAMS)
    if repair:
        # Preserve a working component that uses all 16 inputs. Corrupt six
        # extra units and let the writer compensate without removing them.
        base[:, : bench.BITS * bench.HIDDEN : bench.HIDDEN] = torch.randint(
            -1, 2, (n, bench.BITS), generator=gen
        ).float()
        base[:, (bench.BITS + 1) * bench.HIDDEN] = 1
    probe = F.pad(PROBES.float(), (0, bench.BITS - 2)).expand(n, -1, -1)
    wanted = bench.child(base, probe)
    gold = bench.child(base, q)
    if repair:
        for i, d in enumerate(DIRECTIONS):
            write(base, i + 1, d.expand(n, -1), -coeff[:, i])
    else:
        wanted += response(coeff)
        gold += delta
    out, stopped, edits = rollout(policy, base, wanted, stale=stale, indexed=indexed)
    good = (bench.child(out, q) == gold).all(1)
    return {
        "tasks": n,
        "exact_and_stopped": int((good & stopped).sum()),
        "correct_but_not_stopped": int((good & ~stopped).sum()),
        "wrong_stop": int((~good & stopped).sum()),
        "mean_writes": float(edits.float().mean()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--seed", type=int, default=831)
    p.add_argument("--export", type=Path, help="new JSONL file for verified training transitions")
    args = p.parse_args()
    if args.steps < 1:
        p.error("steps must be positive")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    train, held, harder = problems()
    data = teacher(train)
    if args.export:
        export_data(args.export, *data)
    net = Decoder((96, 3, 4, 256, VOCAB, 16), VOCAB).to(args.device)
    start = time.monotonic()
    fit(net, data, train.count_nonzero(1), args.steps, args.device)
    seconds = time.monotonic() - start
    net.cpu().eval()

    def policy(obs):
        return decode(net, obs)

    gen = torch.Generator().manual_seed(27003)
    a = held[torch.randperm(len(held), generator=gen)[:512]]
    b = harder[torch.randperm(len(harder), generator=gen)[:512]]
    print(
        json.dumps(
            {
                "params": sum(p.numel() for p in net.parameters()),
                "seed": args.seed,
                "steps": args.steps,
                "device": args.device,
                "training_rows": len(train),
                "training_seconds": seconds,
                "zero_probe_tokens": policy(torch.zeros(1, len(PROBES), dtype=torch.long))[
                    0
                ].tolist(),
                "write": evaluate(policy, a, 19),
                "repair": evaluate(policy, b, 31, repair=True),
                "stale_feedback": evaluate(policy, a, 19, stale=True),
                "elapsed": time.monotonic() - start,
            }
        )
    )


if __name__ == "__main__":
    main()
