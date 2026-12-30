# SPDX-License-Identifier: Apache-2.0
"""Compile eight English clauses to a standalone 98-weight bit-serial network."""

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import save
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import induce_machine as im
from train_wsp50 import tokenizer

CONDITIONS = (
    (
        "neither switch is on",
        "only the right switch is on",
        "only the left switch is on",
        "both switches are on",
    ),
    (
        "both switches are off",
        "the right switch alone is lit",
        "the left switch alone is lit",
        "both switches are lit",
    ),
)


# The renderer belongs to the dataset builder, not the neural encoder.
def sentence(style, symbol, flag, digit, nxt):
    a, b = (v[symbol] for v in CONDITIONS)
    state = ("down", "up")[flag]
    action = ("lower", "raise")[nxt]
    value = ("zero", "one")[digit]
    after = ("down", "up")[nxt]
    relative = "keep the flag as it is" if nxt == flag else "flip the flag"
    if style == 0:
        return f"If {a} and the flag is {state}, print {value} and {action} the flag."
    if style == 1:
        return f"When the flag is {state} and {b}, emit {value} and leave the flag {after}."
    if style == 2:
        return f"With the flag {state}, if {a}, write {value} and {relative}."
    if style == 3:
        return f"If {b} and the flag is {state}, write {value} and {action} the flag."
    if style == 4:
        return f"Print {value} and {action} the flag whenever {a} with the flag {state}."
    if style == 5:
        return f"Write {value} and leave the flag {after} when the flag is {state} and {a}."
    if style == 6:
        return f"Whenever {b} with the flag {state}, print {value} and {action} the flag."
    if style == 7:
        return f"Emit {value} and {action} the flag if {a} and the flag is {state}."
    if style == 8:
        return f"With the flag {state}, if {b}, print {value} and {relative}."
    if style == 9:
        return f"When the flag is {state} and {a}, write {value} and {action} the flag."
    if style == 10:
        return f"Print {value} and {relative} whenever {b} with the flag {state}."
    raise ValueError("unknown grammar")


def clauses():
    return [
        sentence(*args)
        for args in itertools.product(range(11), range(4), range(2), range(2), range(2))
    ]


TRAIN_STYLES = (0, 1, 2, 5, 6, 7, 8, 9, 10)


def expanded():
    """Cross sentence fragments without including either test phrasing."""
    result = []
    excluded = set(clauses()[96:160])
    for cond, order, word, verb, first in itertools.product(
        CONDITIONS, range(3), ("if", "whenever"), ("print", "write", "emit"), (True, False)
    ):
        group = []
        for symbol, flag, digit, nxt in itertools.product(range(4), range(2), range(2), range(2)):
            inputs = cond[symbol]
            state = ("down", "up")[flag]
            test = (
                f"{inputs} and the flag is {state}",
                f"the flag is {state} and {inputs}",
                f"{inputs} with the flag {state}",
            )[order]
            condition = f"{word} {test}"
            action = f"{verb} {('zero', 'one')[digit]} and {('lower', 'raise')[nxt]} the flag"
            line = f"{action} {condition}." if first else f"{condition}, {action}."
            group.append(line.capitalize())
        if not excluded.intersection(group):
            result.extend(group)
    return result


def documents(tables, style, rng, varied=False, extra=0):
    # Select the text of each sentence; the encoder never sees these indices.
    shape = (len(tables), 8)
    if style is None:
        allowed = TRAIN_STYLES if varied else TRAIN_STYLES[:3]
        if extra:
            allowed += tuple(range(11, 11 + extra))
        styles = torch.tensor(allowed)[torch.randint(len(allowed), shape, generator=rng)]
        if extra:
            styles[::2] = styles[::2, :1].clone()
    else:
        styles = torch.full(shape, style)
    ids = (
        32 * styles
        + 4 * torch.arange(8)[None]
        + (2 * tables[..., 0] + tables[..., 1]).reshape(shape)
    )
    return ids.gather(1, torch.rand(shape, generator=rng).argsort(1))


@torch.no_grad()
def encode(core, tok, lines, device, *, lexical=False):
    # Like the original experiment, all blocks except the last are frozen.
    # Cache clause features, not answers or information about other clauses.
    encoded = []
    for start in range(0, len(lines), 32):
        ids = [torch.tensor(tok.encode(s), dtype=torch.long) for s in lines[start : start + 32]]
        lengths = torch.tensor([len(t) for t in ids])
        if not all(0 < len(t) <= min(128, len(core.cos)) for t in ids):
            raise ValueError("each clause needs 1-128 tokens")
        seq = nn.utils.rnn.pad_sequence(ids, batch_first=True).to(device)
        raw = x = core.token_embd(seq)
        for layer in core.blk[:-1]:
            x = layer(x, core.cos[: x.size(1)], core.sin[: x.size(1)])
        x = F.normalize(x, dim=-1).cpu() * x.size(-1) ** 0.5
        mask = torch.arange(seq.size(1))[None] < lengths[:, None]
        avg = (x * mask[..., None]).sum(1) / lengths[:, None]
        last = x[torch.arange(len(x)), lengths - 1]
        parts = [avg, last]
        if lexical:
            emb = F.normalize(raw.cpu(), dim=-1) * x.size(-1) ** 0.5
            parts.append((emb * mask[..., None]).sum(1) / lengths[:, None].sqrt())
        encoded.append(torch.cat(parts, -1))
    return torch.cat(encoded).to(device)


class SpecWriter(nn.Module):
    def __init__(self, core, varied=False):
        super().__init__()
        self.core = core.requires_grad_(False)
        self.core.blk[-1].requires_grad_(True)
        width = core.token_embd.weight.size(1)
        # Pool clauses without ordering the conditions or decoding any words in Python.
        self.read = nn.Sequential(
            nn.Linear((3 if varied else 2) * width, 384), nn.GELU(), nn.Linear(384, 256)
        )
        self.observe = nn.Linear(256, width)
        self.emit = nn.Linear(width, 98)
        nn.init.normal_(self.emit.weight, std=0.005)
        nn.init.zeros_(self.emit.bias)

    def forward(self, encoded):
        if encoded.ndim != 3 or encoded.shape[1] != 8:
            raise ValueError("expected eight sentences")
        return self.write(self.read(encoded))

    def write(self, features):
        h = features.mean(1, True)
        x = self.observe(h)
        x = F.normalize(x, dim=-1) * (x.size(-1) ** 0.5 * 0.05)
        x = self.core.blk[-1](x, self.core.cos[:1], self.core.sin[:1])
        return self.emit(F.normalize(x[:, 0], dim=-1) * x.size(-1) ** 0.5)


def save_adapter(model, meta, file, kind):
    state = {
        k: p.detach().cpu().contiguous() for k, p in model.named_parameters() if p.requires_grad
    }
    with file.open("xb") as out:
        out.write(save(state, metadata={"build": meta["build"], "split": "family", "kind": kind}))


def fit(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    rng = torch.Generator().manual_seed(args.seed)
    train, _, _ = im.split(True)
    base, meta = im.m.load_core(args.build, args.tokenizer, args.device)
    model = SpecWriter(base.core, args.varied).to(args.device)
    lines = clauses()
    extra = expanded() if args.expand else []
    lines.extend(extra)
    train_ids = [
        j
        for j in range(len(lines))
        if j // 32 >= 11 or j // 32 in (TRAIN_STYLES if args.varied else TRAIN_STYLES[:3])
    ]
    feats = encode(
        model.core,
        tokenizer(args.tokenizer),
        [lines[i] for i in train_ids],
        args.device,
        lexical=args.varied,
    )
    enc = feats.new_zeros(len(lines), feats.size(1))
    enc[train_ids] = feats
    if args.align:
        # Parallel English sentences, not teacher answers or circuit parameters.
        # A fresh style pairing per update keeps the training episodes unchanged.
        paraphrases = feats.view(len(TRAIN_STYLES), 32, -1)
        pairs = torch.Generator().manual_seed(123)
    opt = torch.optim.AdamW(
        [
            {"params": model.core.blk[-1].parameters(), "lr": 0.00005},
            {"params": model.read.parameters(), "lr": 0.00045},
            {"params": model.observe.parameters(), "lr": 0.0006},
            {"params": model.emit.parameters(), "lr": 0.0003},
        ]
    )
    started = time.monotonic()
    log = []
    for step in range(1, args.steps + 1):
        tables = train[torch.randint(len(train), (128,), generator=rng)]
        doc = documents(tables, None, rng, args.varied, len(extra) // 32)
        x = torch.randint(2, (len(doc), 32, 5, 2), generator=rng)
        truth = im.traces(tables, x).float().to(args.device)
        opt.zero_grad(set_to_none=True)
        pred = im.m.execute(model(enc[doc.to(args.device)]), x.float().to(args.device), hard=False)
        loss = F.binary_cross_entropy(pred.clamp(1e-6, 1 - 1e-6), truth)
        if args.align:
            pick = torch.randint(len(TRAIN_STYLES), (2, 32), generator=pairs)
            ax = model.read(paraphrases[pick.to(args.device), torch.arange(32, device=args.device)])
            disagreement = (ax[0] - ax[1]).square().mean()
            spread = ax.var(1).mean().clamp_min(1e-5)
            loss = loss + 0.25 * disagreement / spread
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        if step == 1 or step % 200 == 0 or step == args.steps:
            row = {
                "step": step,
                "loss": loss.item(),
                "seconds": time.monotonic() - started,
                "accuracy": float(((pred.detach() >= 0.5) == truth).float().mean()),
            }
            log.append(row)
            print(row, flush=True)
    save_adapter(model, meta, args.save, "varied" if args.varied else "english")
    with args.report.open("x") as f:
        json.dump(
            {"source": meta, "seed": args.seed, "steps": args.steps, "history": log},
            f,
            allow_nan=False,
        )


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", required=True)
    p.add_argument("--tokenizer", required=True, type=Path)
    p.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
    p.add_argument("--seed", type=int, default=38212)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--save", required=True, type=Path)
    p.add_argument("--report", required=True, type=Path)
    return p


if __name__ == "__main__":
    os.umask(0o077)
    p = parser()
    p.add_argument("--varied", action="store_true")
    p.add_argument("--align", action="store_true")
    p.add_argument("--expand", action="store_true")
    args = p.parse_args()
    if args.expand and (not args.varied or args.align):
        p.error("expanded training needs --varied without --align")
    if args.align and not args.varied:
        p.error("alignment requires varied English")
    if args.save.exists() or args.report.exists() or args.steps < 1:
        p.error("need fresh paths and positive step count")
    fit(args)
