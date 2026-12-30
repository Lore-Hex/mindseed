# SPDX-License-Identifier: Apache-2.0
"""Learn a four-state, two-input serial neural circuit from sixteen English clauses."""

import json
import os
import sys
import time
from itertools import product
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spec_writer as spec

DIAL = ("north", "east", "south", "west")
FAMILIES = (6, 7, 1, 3)  # XOR, OR, AND and copy-left, high bit first.
TRAIN = (0, 1, 2, 3, 4, 5)


def sentence(style, symbol, state, bit, nxt):
    a, b = (c[symbol] for c in spec.CONDITIONS)
    start, end = DIAL[state], DIAL[nxt]
    digit = ("zero", "one")[bit]
    return (
        f"If {a} and the dial points {start}, print {digit} and turn the dial {end}.",
        f"When the dial points {start} and {b}, emit {digit} and set it to {end}.",
        f"Print {digit} and turn the dial {end} when {b} with the dial pointing {start}.",
        f"If {b} and the dial points {start}, write {digit} and turn the dial {end}.",
        f"Emit {digit} and set it to {end} if {a} and the dial points {start}.",
        f"When the dial points {start} and {a}, write {digit} and turn the dial {end}.",
        f"If {a} and the dial points {start}, write {digit} and turn the dial {end}.",
        f"Print {digit} and turn the dial {end} when {a} with the dial pointing {start}.",
    )[style]


def sentences(styles):
    return [sentence(*args) for args in product(styles, range(4), range(4), range(2), range(4))]


def documents(tables, rng, styles):
    batch = len(tables)
    style = torch.randint(styles, (batch, 16), generator=rng)
    style[::2] = style[::2, :1].clone()
    slots = torch.rand(batch, 16, generator=rng).argsort(1)
    indices = 128 * style + 8 * torch.arange(16) + (tables[..., 0] * 4 + tables[..., 1]).flatten(1)
    return indices.gather(1, slots), slots


def patterns(tables):
    return tables[:, :, 0, 0] @ torch.tensor([8, 4, 2, 1])


def sample(rng, count, *, held):
    tables = torch.randint(4, (count, 4, 4, 2), generator=rng)
    tables[..., 0] %= 2
    choices = FAMILIES if held else tuple(i for i in range(16) if i not in FAMILIES)
    family = torch.tensor(choices)[torch.randint(len(choices), (count,), generator=rng)]
    tables[:, :, 0, 0] = (family[:, None] >> torch.arange(3, -1, -1)) & 1
    return tables


def signs(n):
    return (((torch.arange(2**n)[:, None] >> torch.arange(n - 1, -1, -1)) & 1) * 2 - 1).float()


def transitions(weights):
    """Four inputs (two data and two memory), 32 tanh units, 3 binary outputs."""
    if weights.ndim != 2 or weights.shape[1] != 259:
        raise ValueError("expected 259 parameters")
    rows = weights[:, :256].reshape(-1, 32, 8)
    x = signs(4).to(weights.device)
    h = torch.tanh(x @ rows[:, :, :4].transpose(1, 2) + rows[:, None, :, 4])
    return (h @ rows[:, :, 5:] + weights[:, None, -3:]).view(-1, 4, 4, 3)


def hard(weights):
    values = transitions(weights.cpu())
    if not torch.isfinite(values).all():
        raise ValueError("nonfinite circuit")
    bits = (values >= 0).long()
    return torch.stack([bits[..., 0], 2 * bits[..., 1] + bits[..., 2]], -1)


class DialWriter(nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core = core.requires_grad_(False)
        self.core.blk[-1].requires_grad_(True)
        width = core.token_embd.weight.size(1)
        self.read = nn.Sequential(nn.Linear(3 * width, 256), nn.GELU(), nn.Linear(256, 19))
        self.observe = nn.Linear(7, width)
        self.emit = nn.Linear(width, 19)
        nn.init.normal_(self.emit.weight, std=0.002)
        nn.init.zeros_(self.emit.bias)
        self.register_buffer("codes", signs(7))

    def library(self):
        # Evaluate the possible local programs once per optimizer step.
        x = self.observe(self.codes)[:, None]
        x = F.normalize(x, dim=-1) * (x.size(-1) ** 0.5 * 0.05)
        x = self.core.blk[-1](x, self.core.cos[:1], self.core.sin[:1])
        return self.emit(F.normalize(x[:, 0], dim=-1) * x.size(-1) ** 0.5).reshape(16, 8, 19)

    @staticmethod
    def compose(logits, library):
        prob = torch.sigmoid(logits[..., None] * 2)
        gates = torch.cat([1 - prob, prob], -1)
        mix = (
            gates[:, :, 0, :, None, None]
            * gates[:, :, 1, None, :, None]
            * gates[:, :, 2, None, None, :]
        ).flatten(2)
        pieces = (mix[:, :, :, None] * library[None]).sum(2)
        return torch.cat([pieces[:, :, :16].flatten(1), pieces[:, :, 16:].mean(1)], 1)

    def forward(self, enc):
        if enc.ndim != 3 or enc.shape[1] != 16:
            raise ValueError("expected sixteen English clauses")
        data = self.read(enc)
        addresses = data[:, :, :16]
        logits = addresses.transpose(1, 2).softmax(-1) @ data[:, :, 16:]
        return self.compose(logits, self.library()), addresses, logits


class DialSearch:
    """Recompile alternative latent choices at addresses on a failed path."""

    def __init__(self, model):
        self.library = model.library().detach().cpu()

    def weights(self, draft):
        return DialWriter.compose(draft.reshape(-1, 16, 3), self.library)

    def render(self, draft):
        return hard(self.weights(draft))

    def propose(self, draft, x, lengths, y, noise, device):
        # We see the input which failed, not a reference address, state or
        # chosen correction. Let the observable replay decide between trials.
        current = self.render(draft)
        ids = torch.arange(len(draft))
        state = torch.zeros_like(ids)
        visited = torch.zeros(len(ids), 16, dtype=torch.bool)
        for j in range(int(lengths.max())):
            symbol = x[:, j]
            live = lengths > j
            visited[ids[live], 4 * symbol[live] + state[live]] = True
            state = current[ids, symbol, state, 1]
        logits = draft.flatten(1)
        risk = logits.abs().masked_fill(~visited.repeat_interleave(3, dim=1), torch.inf)
        width = noise.size(1)
        order = risk.argsort(1)
        # Probe low-confidence coordinates first. For short paths also try
        # combinations of two coordinates rather than changing unrelated rows.
        rank = torch.arange(width)[None]
        possible = 3 * visited.sum(1, True)
        primary = order.gather(1, rank % possible)
        secondary = order.gather(1, (rank + rank // possible) % possible)
        mask = torch.zeros(len(ids), width, 48, dtype=torch.bool)
        mask.scatter_(2, primary[:, :, None], True)
        mask.scatter_(2, secondary[:, :, None], True)
        return torch.where(mask, -logits[:, None], logits[:, None]).unsqueeze(2)


def behavioral_loss(weights, tables):
    # Reset the dial to each named starting position. Supervise only the visible
    # output after one and two inputs. Don't give the writer next-state labels.
    pred = transitions(weights)
    digit = pred[..., 0]
    distribution = torch.sigmoid(pred[..., None, 1:] * signs(2).to(weights.device)).prod(-1)
    second = distribution.flatten(1, 2) @ digit.sigmoid().transpose(1, 2)
    labels = tables[..., 0]
    following = labels.transpose(1, 2).gather(
        1, tables[..., 1].flatten(1)[:, :, None].expand(-1, -1, 4)
    )
    first = F.binary_cross_entropy_with_logits(digit, labels.float())
    later = F.binary_cross_entropy(second.clamp(1e-6, 1 - 1e-6), following.float())
    return first + 2 * later


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    rng = torch.Generator().manual_seed(args.seed)
    base, meta = spec.im.m.load_core(args.build, args.tokenizer, args.device)
    model = DialWriter(base.core).to(args.device)
    enc = spec.encode(
        model.core, spec.tokenizer(args.tokenizer), sentences(TRAIN), args.device, lexical=True
    )
    opt = torch.optim.AdamW(
        [
            {"params": model.core.blk[-1].parameters(), "lr": 0.00004},
            {"params": model.observe.parameters(), "lr": 0.0006},
            {"params": model.read.parameters(), "lr": 0.00055},
            {"params": model.emit.parameters(), "lr": 0.0004},
        ]
    )
    log = []
    started = time.monotonic()
    for step in range(1, args.steps + 1):
        tables = sample(rng, 64, held=False)
        ids, slots = documents(tables, rng, len(TRAIN))
        opt.zero_grad(set_to_none=True)
        weights, keys, _ = model(enc[ids.to(args.device)])
        # Ground the named switch / current-dial conditions, not actions.
        bind = F.cross_entropy(keys.flatten(0, 1), slots.flatten().to(args.device))
        loss = behavioral_loss(weights, tables.to(args.device)) + 0.3 * bind
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        if step == 1 or step % 250 == 0 or step == args.steps:
            pred = hard(weights.detach())
            exact = int((pred == tables).flatten(1).all(1).sum())
            row = {
                "step": step,
                "loss": loss.item(),
                "exact_tables": exact,
                "seconds": time.monotonic() - started,
            }
            print(row, flush=True)
            log.append(row)
    spec.save_adapter(model, meta, args.save, "dial")
    with args.report.open("x") as out:
        json.dump(
            {"source": meta, "seed": args.seed, "steps": args.steps, "history": log},
            out,
            allow_nan=False,
        )


if __name__ == "__main__":
    os.umask(0o077)
    p = spec.parser()
    p.set_defaults(steps=3500, seed=109731)
    args = p.parse_args()
    if args.save.exists() or args.report.exists() or args.steps < 1:
        p.error("supply fresh paths and a positive step count")
    train(args)
