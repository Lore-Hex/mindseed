# SPDX-License-Identifier: Apache-2.0
"""Induce unseen two-state bit algorithms from short I/O traces, not rule labels."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import write_machine as m

NAMED = m.RULES + m.NOVEL
SPLIT = 407813
HELD = 2048


def inputs():
    # All 64 possible length-three requests in the same order on every problem.
    symbols = torch.cartesian_prod(*[torch.arange(4)] * 3)
    return torch.stack((symbols // 2, symbols % 2), -1)


def traces(tables, x):
    """Collect only visible output digits. Internal state is never a label."""
    rows = torch.arange(len(tables))[:, None]
    state = torch.zeros(x.shape[:2], dtype=torch.long)
    out = []
    for symbol in (2 * x[..., 0] + x[..., 1]).unbind(-1):
        bit, state = tables[rows, symbol, state].unbind(-1)
        out.append(bit)
    return torch.stack(out, -1)


def demonstrations(tables):
    """The 4, 16 and 64 distinct visible prefixes suffice; remove repeats."""
    y = traces(tables, inputs()[None])
    values = torch.cat([y[:, ::16, 0], y[:, ::4, 1], y[:, :, 2]], 1)
    return values.float() * 2 - 1


def references():
    tables = []
    for rule in NAMED:
        table = []
        for n in range(4):
            x, y = divmod(n, 2)
            pair = []
            for s in (0, 1):
                value = {
                    "add": x + y + s,
                    "subtract": x - y - s,
                    "reverse_subtract": y - x - s,
                    "and": x & y,
                    "copy": x,
                    "xor": x ^ y,
                    "or": x | y,
                }[rule]
                pair.append([value % 2, int(value not in (0, 1))])
            table.append(pair)
        assert m.equivalent(table, rule)
        tables.append(table)
    return torch.tensor(tables)


def split(family=False):
    bits = (torch.arange(65536)[:, None] >> torch.arange(16)) & 1
    tables = bits.view(-1, 4, 2, 2)
    # Exclude every one-state function (unreachable or indistinguishable state).
    # With initial state fixed at zero the remaining representations are unique.
    reachable = tables[:, :, 0, 1].any(1)
    distinct = (tables[:, :, 0, 0] != tables[:, :, 1, 0]).any(1)
    keep = reachable & distinct
    for ref in references():
        keep &= (tables != ref).flatten(1).any(1)
    tables = tables[keep]
    order = torch.randperm(len(tables), generator=torch.Generator().manual_seed(SPLIT))
    if family:
        # Withhold every machine with any named rule's first-digit mapping,
        # including machines with completely different hidden transitions.
        shuffled = tables[order]
        first = shuffled[:, None, :, 0, 0]
        held = (first == references()[None, :, :, 0, 0]).all(2).any(1)
        return shuffled[~held], shuffled[held], references()
    return tables[order[HELD:]], tables[order[:HELD]], references()


class Inducer(m.MachineWriter):
    def __init__(self, core):
        super().__init__(core)
        self.observe = nn.Linear(84, self.observe.out_features)
        self.register_buffer("prefix", torch.arange(84)[None] < torch.tensor([[4], [20], [84]]))

    def forward(self, demos):
        return self.write(demos[:, None] * self.prefix)


def same(left, right):
    """Compare arbitrary two-state machines from the same starting state."""
    todo, seen = [(0, 0)], set()
    while todo:
        a, b = todo.pop()
        if (a, b) in seen:
            continue
        seen.add((a, b))
        for i in range(4):
            bit, na = left[i][a]
            other, nb = right[i][b]
            if bit != other:
                return False
            todo.append((na, nb))
    return True


@torch.no_grad()
def score(model, tables, device):
    demos = demonstrations(tables)
    weights = torch.cat([model(x.to(device)).cpu() for x in demos.split(64)])
    raw = m.transition(weights)
    if not torch.isfinite(raw).all():
        raise ValueError("nonfinite machine")
    learned = (raw >= 0).int().tolist()
    return [same(a, b) for a, b in zip(learned, tables.tolist(), strict=True)]


def train(args):
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed)
    train, test, named = split(args.family)
    support = demonstrations(train)
    if args.tiny:
        model = nn.Sequential(
            nn.Linear(84, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, m.HIDDEN * 6 + 2),
        ).to(args.device)
        meta = {"recipe": "mlp-256", "trainable": sum(p.numel() for p in model.parameters())}
        opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    else:
        base, meta = m.load_core(args.build, args.tokenizer, args.device)
        model = Inducer(base.core).to(args.device)
        opt = torch.optim.AdamW(
            [
                {"params": model.core.blk[-1].parameters(), "lr": 0.00005},
                {"params": model.observe.parameters(), "lr": 0.001},
                {"params": model.emit.parameters(), "lr": 0.0003},
            ]
        )
    report = {
        "source": meta,
        "steps": args.steps,
        "seed": args.seed,
        "split": SPLIT,
        "family": args.family,
        "train": len(train),
        "test": len(test),
        "history": [],
    }
    started = time.monotonic()
    for step in range(args.steps):
        idx = torch.randint(len(train), (96,), generator=rng)
        x = torch.randint(2, (len(idx), 32, 5, 2), generator=rng)
        truth = traces(train[idx], x).float().to(args.device)
        opt.zero_grad(set_to_none=True)
        weights = model(support[idx].to(args.device))
        pred = m.execute(weights, x.float().to(args.device), hard=False)
        loss = F.binary_cross_entropy(pred.clamp(1e-6, 1 - 1e-6), truth)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        if step % 200 == 0 or step == args.steps - 1:
            row = {
                "step": step + 1,
                "loss": loss.item(),
                "seconds": time.monotonic() - started,
                "bit_accuracy": float(((pred.detach() >= 0.5) == truth).float().mean()),
            }
            print(row, flush=True)
            report["history"].append(row)
    model.eval()
    report["seen_sample"] = sum(score(model, train[:HELD], args.device))
    result = score(model, test, args.device)
    report["unseen"] = sum(result)
    report["unseen_bits"] = "".join(str(int(b)) for b in result)
    report["named"] = dict(zip(NAMED, score(model, named, args.device), strict=True))
    print(report["seen_sample"], report["unseen"], report["named"])
    if args.save:
        from safetensors.torch import save

        state = {
            k: p.detach().cpu().contiguous() for k, p in model.named_parameters() if p.requires_grad
        }
        with args.save.open("xb") as out:
            out.write(save(state, metadata={"build": meta["build"], "split": "family"}))
    with args.report.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
    p.add_argument("--build")
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--family", action="store_true")
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--seed", type=int, default=120195)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--save", type=Path, help="Private MS-100M family-split adapter for repair")
    args = p.parse_args()
    if not args.tiny and not (args.build and args.tokenizer):
        p.error("supply --build and --tokenizer for MS-100M")
    if args.save and (args.save.exists() or args.tiny or not args.family):
        p.error("--save requires a fresh path, MS-100M and --family")
    if args.report.exists():
        p.error("report exists")
    os.umask(0o077)
    train(args)
