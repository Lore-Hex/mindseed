# SPDX-License-Identifier: Apache-2.0
"""Repair a neural circuit from its own behavior and a black-box counterexample."""

import json
import os
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import induce_machine as im
import spec_writer as spec


def restore(model, path, build, kind):
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    with safe_open(path, framework="pt", device="cpu") as f, torch.no_grad():
        meta = f.metadata() or {}
        if (meta.get("build"), meta.get("split"), meta.get("kind", "trace")) != (
            build,
            "family",
            kind,
        ):
            raise ValueError("wrong base or split")
        if set(f.keys()) != params.keys():
            raise ValueError("wrong adapter")
        for k, p in params.items():
            t = f.get_tensor(k)
            if t.dtype != p.dtype or t.shape != p.shape or not torch.isfinite(t).all():
                raise ValueError("bad adapter tensor")
            p.copy_(t)
    return model.eval()


def hard(weights):
    values = im.m.transition(weights.cpu())
    if not torch.isfinite(values).all():
        raise ValueError("nonfinite circuit")
    return (values >= 0).long()


def jitter(count, step, rng):
    level = 0 if step == 0 else 0.3 if step < 4 else 0.55
    return level * torch.randn(count, 8, 2, generator=rng)


def prefixes():
    seq = im.inputs()
    seq = 2 * seq[..., 0] + seq[..., 1]
    x = torch.cat([seq[::16], seq[::4], seq])
    length = torch.tensor([1] * 4 + [2] * 16 + [3] * 64)
    return x, length


PREFIX, LENGTH = prefixes()


def feedback(tables, observations):
    """Batched shortest-witness search over visible examples, not teacher states."""
    diff = observations != im.demonstrations(tables)
    index = diff.long().argmax(1)
    rows = torch.arange(len(index))
    return PREFIX[index], LENGTH[index] * diff.any(1), observations[rows, index]


def evidence(tables, inputs, lengths, target, *, initial=None):
    """Record where the *candidate* went along the failing input prefix."""
    rows = torch.arange(len(tables))
    path = torch.zeros(len(tables), 3, 8)
    state = torch.zeros(len(tables), dtype=torch.long) if initial is None else initial
    for j, sym in enumerate(inputs.unbind(1)):
        edge = 2 * sym + state
        live = lengths > j
        path[rows[live], lengths[live] - j - 1, edge[live]] = 1.0
        state = tables[rows, sym, state, 1]
    last, previous, first = path.unbind(1)
    cells = tables.view(-1, 8, 2).float() * 2 - 1
    peer = cells.view(-1, 4, 2, 2).flip(2).reshape(-1, 8, 2)
    desired = last * target[:, None]
    # The same local update policy is applied to all eight edges. No rule names
    # or hidden states of the reference machine enter these features.
    info = torch.stack(
        [
            last,
            previous,
            first,
            desired,
            (desired * peer[:, :, 0]).sum(1, True).expand_as(last),
            torch.arange(8).remainder(2).expand_as(last).float(),
            lengths[:, None].expand_as(last).float() / 3,
        ],
        -1,
    )
    return torch.cat([cells, peer, info], -1)


class Reviser(im.m.MachineWriter):
    def __init__(self, core):
        super().__init__(core)
        self.repair = nn.Sequential(
            nn.Linear(11, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2)
        )
        self.observe = nn.Linear(16, self.observe.out_features)
        nn.init.zeros_(self.repair[-1].bias)

    def forward(self, x, noise=None):
        delta = self.repair(x)
        changed = x[:, :, :2] + delta
        if noise is not None:
            changed = changed + noise
        return self.write(torch.tanh(changed * 2).reshape(-1, 1, 16))


class LocalWriter(nn.Module):
    """Generate two hidden units per candidate edge, with shared learned addressing."""

    def __init__(self, core):
        super().__init__()
        self.core = core.requires_grad_(False)
        self.core.blk[-1].requires_grad_(True)
        width = core.token_embd.weight.size(1)
        self.observe = nn.Linear(5, width)
        self.emit = nn.Linear(width, 14)
        nn.init.normal_(self.emit.weight, std=0.001)
        nn.init.zeros_(self.emit.bias)
        # Evaluate MS on the 8 addresses x 4 latent channels once per batch.
        self.register_buffer(
            "codes", ((torch.arange(32)[:, None] >> torch.arange(4, -1, -1)) & 1).float() * 2 - 1
        )

    def library(self):
        x = self.observe(self.codes)[:, None]
        x = F.normalize(x, dim=-1) * (x.size(-1) ** 0.5 * 0.05)
        for layer in self.core.blk:
            x = layer(x, self.core.cos[:1], self.core.sin[:1])
        return self.emit(F.normalize(x[:, 0], dim=-1) * x.size(-1) ** 0.5).view(8, 4, 14)

    def forward(self, logits):
        p = torch.sigmoid(4 * logits[..., None])
        mix = torch.cat([1 - p, p], -1)
        gates = (mix[:, :, 0, :, None] * mix[:, :, 1, None, :]).flatten(2)
        outputs = (gates[:, :, :, None] * self.library()[None]).sum(2)
        return torch.cat([outputs[:, :, :12].flatten(1), outputs[:, :, 12:].mean(1)], 1)


class LocalReviser(nn.Module):
    def __init__(self, core):
        super().__init__()
        self.writer = LocalWriter(core)
        self.repair = nn.Sequential(
            nn.Linear(11, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2)
        )
        nn.init.zeros_(self.repair[-1].bias)

    def forward(self, x, noise=None):
        z = x[:, :, :2] + self.repair(x)
        return self.writer(z if noise is None else z + noise)


def load_repair(core, path, build, device):
    with safe_open(path, framework="pt", device="cpu") as f:
        kind = f.metadata()["kind"]
    model = {"local": LocalReviser, "repair": Reviser}[kind](core).to(device)
    return restore(model, path, build, kind)


def load_language(core, path, build, device):
    with safe_open(path, framework="pt", device="cpu") as f:
        kind = f.metadata()["kind"]
    if kind not in ("english", "varied"):
        raise ValueError("expected English adapter")
    varied = kind == "varied"
    model = spec.SpecWriter(core, varied).to(device)
    return restore(model, path, build, kind), varied


@torch.no_grad()
def drafts(core, train, options, rng):
    # Include real near misses as well as drafts from incomplete observations.
    model = restore(im.Inducer(core).to(options.device), options.initial, options.build, "trace")
    demos = im.demonstrations(train)
    mask = torch.rand(demos.shape, generator=rng) < torch.rand(len(demos), 1, generator=rng) * 0.25
    mask[::6] = False
    noisy = demos.masked_fill(mask, 0)
    return torch.cat([hard(model(row.to(options.device))) for row in noisy.split(128)])


def fit(args):
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed)
    train, _, _ = im.split(True)
    base, meta = im.m.load_core(args.build, args.tokenizer, args.device)
    raw = drafts(base.core, train, args, rng)
    target = im.demonstrations(train)
    fresh = raw.clone()
    model = (LocalReviser if args.local else Reviser)(base.core).to(args.device)
    net = model.writer if args.local else model
    opt = torch.optim.AdamW(
        [
            {"params": net.core.blk[-1].parameters(), "lr": 5e-5},
            {"params": model.repair.parameters(), "lr": 0.003},
            {"params": net.observe.parameters(), "lr": 0.001},
            {"params": net.emit.parameters(), "lr": 0.0003},
        ]
    )
    log = []
    started = time.monotonic()
    for step in range(1, args.steps + 1):
        idx = torch.randint(len(train), (128,), generator=rng)
        current = fresh[idx].clone()
        # On-policy examples mixed with restarts and local perturbations of
        # our own proposed circuits. The oracle is used for I/O only.
        current[:64] = raw[idx[:64]]
        current[:32] ^= (torch.rand(current[:32].shape, generator=rng) < 0.09).long()
        x, lens, y = feedback(current, target[idx])
        z = evidence(current, x, lens, y)
        q = torch.randint(2, (len(idx), 32, 5, 2), generator=rng)
        q[:, 0, :3] = torch.stack([x // 2, x % 2], -1)
        if args.replay:
            # Retest the short prefixes already known to work before this failure.
            q[:, 1:17, :2] = im.inputs()[::4, :2]
        truth = im.traces(train[idx], q).float().to(args.device)
        opt.zero_grad(set_to_none=True)
        weights = model(z.to(args.device))
        p = im.m.execute(weights, q.float().to(args.device), hard=False)
        risk = F.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), truth, reduction="none")
        focus = (torch.arange(5)[None] == lens[:, None] - 1).to(args.device)
        loss = risk.mean() + 0.45 * (risk[:, 0] * focus).sum(1).mean()
        if args.replay:
            keep = (torch.arange(1, 3)[None] < lens[:, None]).to(args.device)
            loss = loss + 1.5 * (risk[:, 1:17, :2].mean(1) * keep).sum(1).mean()
        if args.preserve:
            # Don't destroy the program to fix one answer. Use the *draft's*
            # transition at every unvisited edge, never a reference state.
            output = im.m.transition(weights).view(-1, 8, 2)
            old = current.reshape(-1, 8, 2).float().to(args.device)
            visited = z[:, :, 4:7].sum(-1).bool().to(args.device)
            stay = F.binary_cross_entropy_with_logits(output, old, reduction="none")
            loss = loss + 1.5 * (stay * (~visited).unsqueeze(-1)).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        result = hard(weights.detach())
        hit = (im.demonstrations(result) == target[idx]).all(1)
        fresh[idx] = torch.where(hit[:, None, None, None], raw[idx], result)
        if step == 1 or step % 250 == 0 or step == args.steps:
            row = {
                "step": step,
                "loss": loss.item(),
                "seconds": time.monotonic() - started,
                "start": int((lens == 0).sum()),
                "end": int(hit.sum()),
            }
            log.append(row)
            print(row, flush=True)
    spec.save_adapter(model, meta, args.save, "local" if args.local else "repair")
    with args.report.open("x") as f:
        json.dump(
            {"source": meta, "seed": args.seed, "steps": args.steps, "history": log},
            f,
            allow_nan=False,
        )


if __name__ == "__main__":
    os.umask(0o077)
    p = spec.parser()
    p.add_argument("--local", action="store_true")
    p.add_argument("--preserve", action="store_true")
    p.add_argument("--replay", action="store_true")
    p.add_argument("--initial", type=Path, required=True)
    args = p.parse_args()
    if args.save.exists() or args.report.exists() or args.steps < 1:
        p.error("need fresh paths and positive step count")
    fit(args)
