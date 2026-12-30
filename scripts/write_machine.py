# SPDX-License-Identifier: Apache-2.0
"""Can MS-100M write a whole bit-serial RNN using only input/output demonstrations?"""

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
from weight_writer import load_core

RULES = ("add", "subtract", "xor", "or")
NOVEL = ("reverse_subtract", "and", "copy")
HIDDEN = 16
BITS = 5
SHOTS = 12


def examples(rng, batch, length, count, rules=RULES):
    # Identical inputs across tasks. Only the demonstrated output differs.
    x, y = torch.randint(2**length, (2, batch, count), generator=rng, dtype=torch.long)
    shifts = torch.arange(length)

    def bits(v):
        return ((v[..., None] >> shifts) & 1).float()

    answers = {"add": x + y, "subtract": x - y, "xor": x ^ y, "or": x | y}
    if rules != RULES:
        answers.update({"reverse_subtract": y - x, "and": x & y, "copy": x})
    inputs = torch.stack([bits(x), bits(y)], -1).repeat(len(rules), 1, 1, 1)
    output = bits(torch.cat([answers[rule] for rule in rules]))
    return inputs, output


class MachineWriter(nn.Module):
    """One numeric token per worked example; the final token emits all 98 weights."""

    def __init__(self, core, adjacent=False):
        super().__init__()
        self.core = core.requires_grad_(False)
        self.core.blk[-1].requires_grad_(True)
        width = core.token_embd.weight.size(1)
        self.adjacent = adjacent
        self.observe = nn.Linear(64 if adjacent else 3 * BITS, width)
        self.emit = nn.Linear(width, HIDDEN * 6 + 2)
        nn.init.normal_(self.emit.weight, std=0.01)
        nn.init.zeros_(self.emit.bias)

    def forward(self, inputs, answers):
        if self.adjacent:
            # Histogram of successive (input, input, output) triples within each
            # demonstration. No cross-example transitions or inferred state labels.
            ids = (4 * inputs[..., 0] + 2 * inputs[..., 1] + answers).long()
            windows = 8 * ids[..., :-1] + ids[..., 1:]
            bins = (windows[..., None] == torch.arange(64, device=inputs.device)).float()
            demos = bins.sum(2)
        else:
            demos = 2 * torch.cat([inputs, answers.unsqueeze(-1)], -1).flatten(2) - 1
        return self.write(demos)

    def write(self, demos):
        x = self.observe(demos)
        x = F.normalize(x, dim=-1) * (x.size(-1) ** 0.5 * 0.05)
        for layer in self.core.blk:
            x = layer(x, self.core.cos[: x.size(1)], self.core.sin[: x.size(1)])
        return self.emit(F.normalize(x[:, -1], dim=-1) * x.size(-1) ** 0.5)


def transition(weights):
    # All possible combinations of two data bits and one state bit. The host
    # supplies only the wiring; both affine maps and every bias come from MS.
    x = torch.arange(8, device=weights.device)
    signs = torch.stack([x // 4, (x // 2) % 2, x % 2, torch.ones_like(x)], 1).float() * 2 - 1
    rows = weights[:, :-2].reshape(-1, HIDDEN, 6)
    h = torch.tanh(signs @ rows[:, :, :4].transpose(1, 2))
    return (h @ rows[:, :, 4:] + weights[:, None, -2:]).view(-1, 4, 2, 2)


def execute(weights, inputs, *, hard):
    """Roll forward one bit at a time. No task name, examples, answers or carry labels."""
    batch, count = inputs.shape[:2]
    rows = torch.arange(batch, device=weights.device)[:, None]
    table = transition(weights)
    table = (table >= 0).float() if hard else torch.sigmoid(table)
    selected = table[rows[:, :, None], (2 * inputs[..., 0] + inputs[..., 1]).long()]
    state = inputs.new_zeros(batch, count, 1)
    output = []
    for step in selected.unbind(2):
        result = step[:, :, 0] * (1 - state) + step[:, :, 1] * state
        output.append(result[:, :, 0])
        state = result[:, :, 1:]
    return torch.stack(output, 2)


def equivalent(table, rule):
    """Check every reachable pair of machine state and reference state, for all lengths."""
    if rule not in RULES + NOVEL:
        raise ValueError("unknown rule")
    todo, seen = [(0, 0)], set()
    while todo:
        state, ref = todo.pop()
        if (state, ref) in seen:
            continue
        seen.add((state, ref))
        for n in range(4):
            x, y = divmod(n, 2)
            value = {
                "add": x + y + ref,
                "subtract": x - y - ref,
                "xor": x ^ y,
                "or": x | y,
                "reverse_subtract": y - x - ref,
                "and": x & y,
                "copy": x,
            }[rule]
            digit, new = table[n][state]
            if digit != value % 2:
                return False
            todo.append((int(new), int(value < 0 or value > 1)))
    return True


@torch.no_grad()
def evaluate(model, device):
    rng = torch.Generator().manual_seed(530091)
    shots = examples(rng, 32, BITS, SHOTS)
    weights = model(*(v.to(device) for v in shots)).cpu()
    if not torch.isfinite(weights).all():
        raise ValueError("nonfinite machine")
    scores = {}
    for length in (8, 16, 32, 48):
        x, expected = examples(rng, 32, length, 128)
        correct = execute(weights, x, hard=True) == expected
        scores[length] = {}
        for rule, group in zip(RULES, correct.chunk(len(RULES)), strict=True):
            whole = group.all(-1)
            scores[length][rule] = {
                "correct": int(whole.sum()),
                "total": whole.numel(),
                "perfect_machines": int(whole.all(1).sum()),
                "machines": len(group),
                "bits": float(group.float().mean()),
            }
    return scores


@torch.no_grad()
def audit(model, device, seed, rules=RULES):
    # New demonstrations, independent of the finite sampled sequences.
    gen = torch.Generator().manual_seed(seed)
    if rules[: len(RULES)] != RULES:
        raise ValueError("lookup control requires the four training rules first")
    shots = examples(gen, 128, BITS, SHOTS, rules)
    labels = shots[1].chunk(len(rules))
    library = torch.stack(labels[: len(RULES)], 1)
    result = {}
    for rule, x, y in zip(rules, shots[0].chunk(len(rules)), labels, strict=True):
        weights = torch.cat(
            [
                model(a.to(device), b.to(device)).cpu()
                for a, b in zip(x.split(16), y.split(16), strict=True)
            ]
        )
        if not torch.isfinite(weights).all():
            raise ValueError("nonfinite machine")
        tables = (transition(weights) >= 0).int().tolist()
        # A lookup control can select a known algorithm if exactly one matches.
        matches = (y[:, None] == library).flatten(2).all(-1)
        unique = matches.sum(1) == 1
        result[rule] = {
            "equivalent": sum(equivalent(t, rule) for t in tables),
            "machines": len(tables),
            "lookup_equivalent": int(unique.sum()) if rule in RULES else 0,
            "lookup_abstained": int((~unique).sum()),
        }
    return result


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    rng = torch.Generator().manual_seed(args.seed)
    base, meta = load_core(args.build, args.tokenizer, args.device)
    model = MachineWriter(base.core, args.adjacent).to(args.device).train()
    if args.audit_only:
        from safetensors.torch import load_file

        state = load_file(args.audit_only)
        params = {k: p for k, p in model.named_parameters() if p.requires_grad}
        if state.keys() != params.keys():
            raise ValueError("unexpected writer parameters")
        with torch.no_grad():
            for name, p in params.items():
                t = state[name]
                if p.shape != t.shape or t.dtype != p.dtype or not torch.isfinite(t).all():
                    raise ValueError("invalid writer tensor")
                p.copy_(t)
        seed = 915082
        scores = audit(model.eval(), args.device, seed, RULES + NOVEL)
        with args.report.open("x") as file:
            json.dump(
                {
                    "source": meta,
                    "adjacent": args.adjacent,
                    "audit_seed": seed,
                    "equivalence": scores,
                },
                file,
                indent=2,
                allow_nan=False,
            )
        print(scores)
        return
    opt = torch.optim.AdamW(
        [
            {"params": model.core.blk[-1].parameters(), "lr": 0.00003},
            {"params": model.observe.parameters(), "lr": 0.0006},
            {"params": model.emit.parameters(), "lr": 0.00015},
        ]
    )
    report = {
        "source": meta,
        "steps": args.steps,
        "seed": args.seed,
        "adjacent": args.adjacent,
        "history": [],
    }
    start = time.monotonic()
    for step in range(args.steps):
        x, y = (v.to(args.device) for v in examples(rng, 8, BITS, SHOTS + 24))
        opt.zero_grad(set_to_none=True)
        weights = model(x[:, :SHOTS], y[:, :SHOTS])
        p = execute(weights, x[:, SHOTS:], hard=False)
        loss = F.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), y[:, SHOTS:])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step % 100 == 0 or step == args.steps - 1:
            hits = ((p.detach() >= 0.5) == y[:, SHOTS:]).all(-1)
            row = {
                "step": step + 1,
                "loss": loss.item(),
                "seconds": time.monotonic() - start,
                "acc": [float(g.float().mean()) for g in hits.chunk(len(RULES))],
            }
            print(row, flush=True)
            report["history"].append(row)
    report["results"] = evaluate(model.eval(), args.device)
    report["equivalence"] = audit(model, args.device, 60153)
    print(report["equivalence"])
    print(report["results"][48])
    if args.save:
        from safetensors.torch import save

        with args.save.open("xb") as file:
            file.write(
                save(
                    {
                        key: p.detach().cpu().contiguous()
                        for key, p in model.named_parameters()
                        if p.requires_grad
                    }
                )
            )
    with args.report.open("x") as file:
        json.dump(report, file, indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
    p.add_argument("--build", required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--steps", type=int, default=900)
    p.add_argument("--adjacent", action="store_true")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--save", type=Path)
    group.add_argument("--audit-only", type=Path)
    p.add_argument("--seed", type=int, default=70192)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    if args.report.exists() or (args.save and args.save.exists()):
        p.error("report exists")
    os.umask(0o077)
    train(args)
