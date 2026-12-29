# SPDX-License-Identifier: Apache-2.0
"""From-scratch, synthetic weight generation. No downloads, model files or task IDs as inputs."""

import argparse
import json
import math
import time

import torch
from torch import nn
from torch.nn import functional as F

BITS, HIDDEN = 16, 64
PARAMS = (BITS + 2) * HIDDEN + 1
SUPPORT, QUERY = 64, 64
TRAIN = ("bit", "majority3", "parity2", "linear")
MODES = ("single", "pairs", "ordered", "signed", "ridge_signed")
EVAL = (*TRAIN, "held_pair", "majority5", "parity3")
PAIRS = torch.triu_indices(BITS, BITS, offset=1)


def tasks(kind, count, gen):
    # Unique binary inputs: a shuffled low byte without replacement, independent
    # remaining bits, then a random column permutation. No support/query collision.
    def rand(*shape):
        return torch.rand(*shape, generator=gen)

    def signs(*shape):
        return (rand(*shape) < 0.5).float() * 2 - 1

    n = SUPPORT + QUERY
    byte = rand(count, 256).argsort(1)[:, :n]
    low = ((byte.unsqueeze(-1) >> torch.arange(8)) & 1).float() * 2 - 1
    x = torch.cat([low, signs(count, n, BITS - 8)], -1)
    order = rand(count, BITS).argsort(1)
    x = x.gather(2, order[:, None].expand_as(x))
    if kind in ("parity2", "held_pair"):
        # Withhold (0,1), (2,3), ... from the two-input parity training tasks.
        matches = PAIRS[0] // 2 == PAIRS[1] // 2
        options = PAIRS[:, matches if kind == "held_pair" else ~matches].T
        cols = options[torch.randint(len(options), (count,), generator=gen)]
        y = x.gather(2, cols[:, None].expand(-1, n, -1)).prod(2) * signs(count, 1)
    elif kind == "linear":
        w = torch.randn(count, BITS, 1, generator=gen)
        y = x.bmm(w).squeeze(-1).sign()
    else:
        width = {"bit": 1, "majority3": 3, "majority5": 5, "parity3": 3}[kind]
        cols = rand(count, BITS).argsort(1)[:, :width]
        relevant = x.gather(2, cols[:, None].expand(-1, n, -1)) * signs(count, 1, width)
        y = relevant.prod(2) if kind == "parity3" else relevant.sum(2).sign()
    return x[:, :SUPPORT], y[:, :SUPPORT], x[:, SUPPORT:], y[:, SUPPORT:]


def features(x):
    return torch.cat([x, x[:, :, PAIRS[0]] * x[:, :, PAIRS[1]]], 2)


def summary(x, y, pairs):
    # A fixed, permutation-invariant sketch, not a learned parser.
    z = features(x) if pairs else x
    s = (z * y.unsqueeze(-1)).mean(1)
    return F.pad(s, (0, BITS + PAIRS.size(1) - s.size(1)))


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.ffn = nn.Sequential(
            nn.LayerNorm(1536), nn.Linear(1536, 1280), nn.GELU(), nn.Linear(1280, 1536)
        )

    def forward(self, x):
        return x + self.ffn(x)


def compiler():
    return nn.Sequential(
        nn.Linear(BITS + PAIRS.size(1), 1536),
        Residual(),
        Residual(),
        nn.LayerNorm(1536),
        nn.Linear(1536, PARAMS),
    )


def child(params, x):
    """A standalone 16 -> 64 -> 1 ReLU classifier. Only generated weights and fresh x."""
    weight, bias, readout, offset = params.split([BITS * HIDDEN, HIDDEN, HIDDEN, 1], -1)
    h = F.relu(x.bmm(weight.view(-1, BITS, HIDDEN)) + bias[:, None])
    return h.bmm(readout[:, :, None]).squeeze(2) + offset


def fit_linear(x, y):
    gram = x.transpose(1, 2).bmm(x) + torch.eye(BITS)
    return torch.linalg.solve(gram, x.transpose(1, 2).bmm(y.unsqueeze(2))).squeeze(2)


def generate(net, device, x, y, mode):
    context = summary(x, y, mode != "single")
    if mode in ("single", "pairs"):
        return net(context.to(device))
    if mode == "ridge_signed":
        context[:, :BITS] = fit_linear(x, y)
    signs = torch.ones_like(context[:, :BITS])
    if mode in ("signed", "ridge_signed"):
        signs[context[:, :BITS] < 0] = -1
    # Sort by strongest absolute singleton or pair association, using only
    # support labels. Undo the ordering in the weights, not on future inputs.
    strength = context[:, :BITS].abs()
    for ends in PAIRS:
        strength.scatter_reduce_(1, ends.expand(len(x), -1), context[:, BITS:].abs(), "amax")
    order = strength.argsort(1, descending=True)
    ordered = (x * signs[:, None]).gather(2, order[:, None].expand_as(x))
    inputs = summary(ordered, y, True)
    inputs[:, :BITS] = (context[:, :BITS] * signs).gather(1, order)
    params = net(inputs.to(device))
    first, rest = params.split([BITS * HIDDEN, PARAMS - BITS * HIDDEN], 1)
    inverse = order.argsort(1).to(device)
    restored = first.view(-1, BITS, HIDDEN).gather(1, inverse[:, :, None].expand(-1, -1, HIDDEN))
    return torch.cat([(restored * signs[:, :, None].to(device)).flatten(1), rest], 1)


@torch.no_grad()
def evaluate(net, device, mode, count, eval_seed):
    pairs = mode != "single"
    results = {}
    for i, kind in enumerate(EVAL):
        x, y, q, gold = tasks(kind, count, torch.Generator().manual_seed(eval_seed + i))
        context = summary(x, y, pairs)
        params = generate(net, device, x, y, mode).cpu()
        logits = child(params, q)
        shuffled = child(params.roll(1, 0), q)
        basis = features(q) if pairs else q
        score = basis.bmm(context[:, : basis.shape[2], None]).squeeze(-1)
        cols = context.abs().argmax(1, keepdim=True)
        strongest = basis.gather(2, cols[:, None].expand(-1, QUERY, 1)).squeeze(2)
        strongest *= context.gather(1, cols).sign()
        # Fixed regularizer on raw bits, no task-family oracle.
        ridge = q.bmm(fit_linear(x, y).unsqueeze(2)).squeeze(2)
        # Use a perfect singleton/pair when one exists, otherwise raw-bit ridge.
        hybrid = torch.where(context.abs().amax(1, keepdim=True) == 1, strongest, ridge)

        def accuracy(pred, labels=gold):
            if not torch.isfinite(pred).all():
                raise ValueError("nonfinite prediction")
            return round(float(((pred >= 0) == (labels > 0)).float().mean()), 5)

        results[kind] = {
            "child": accuracy(logits),
            "shuffled": accuracy(shuffled),
            "correlation": accuracy(score),
            "strongest": accuracy(strongest),
            "ridge": accuracy(ridge),
            "hybrid": accuracy(hybrid),
        }
    return results


def run(args, mode):
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed + 150)
    net = compiler().to(args.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.00025)
    start = time.monotonic()
    for step in range(args.steps):
        batch = [tasks(kind, args.batch // len(TRAIN), gen) for kind in TRAIN]
        x, y, q, gold = [torch.cat(parts) for parts in zip(*batch, strict=True)]
        params = generate(net, args.device, x, y, mode)
        logits = child(params, q.to(args.device))
        loss = F.softplus(-logits * gold.to(args.device)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.param_groups[0]["lr"] = 0.00025 * (0.55 + 0.45 * math.cos(math.pi * step / args.steps))
        opt.step()
        if step == 0 or (step + 1) % 250 == 0 or step + 1 == args.steps:
            current = loss.item()
            if not math.isfinite(current):
                raise ValueError("nonfinite loss")
            print(
                json.dumps(
                    {
                        "mode": mode,
                        "step": step + 1,
                        "loss": current,
                        "seconds": time.monotonic() - start,
                    }
                ),
                flush=True,
            )
    metrics = evaluate(net.eval(), args.device, mode, args.eval_tasks, args.eval_seed)
    print(
        json.dumps(
            {
                "mode": mode,
                "seed": args.seed,
                "eval_seed": args.eval_seed,
                "device": args.device,
                "parameters": sum(p.numel() for p in net.parameters()),
                "child_params": PARAMS,
                "training_tasks": args.steps * args.batch,
                "eval_tasks_per_family": args.eval_tasks,
                "seconds": time.monotonic() - start,
                "metrics": metrics,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--mode", choices=[*MODES, "all"], default="all")
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-seed", type=int, default=82100)
    parser.add_argument("--eval-tasks", type=int, default=256)
    args = parser.parse_args()
    if args.batch % len(TRAIN) or args.batch < 4 or args.steps < 1 or args.eval_tasks < 2:
        parser.error("positive steps, batch divisible by four and >=2 evaluation tasks required")
    torch.set_num_threads(4)
    for feature_mode in MODES:
        if args.mode in (feature_mode, "all"):
            run(args, feature_mode)
