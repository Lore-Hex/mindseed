# SPDX-License-Identifier: Apache-2.0
"""Train an MS-100M tensor-program writer on synthetic networks, never on solver labels."""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from edit_policy import Controller

STEPS = 8
OPS = ("current", "previous", "contrast", "context", "anchor", "between", "within", "replay")
FEATURES = 16


def length(x):
    return x.square().sum(-1, keepdim=True).clamp_min(1e-12).sqrt()


def unit(x):
    return x / length(x)


def scatter(x):
    gram = x.transpose(1, 2) @ x
    return gram / length(gram.flatten(1)).unsqueeze(2)


class Operands:
    """Measurements on the subject. Shapes are [episode, example or output, feature]."""

    def __init__(self, x, labels, gaps, anchors, classes):
        # Use the same units for all dimensions, even on subjects with outlier channels.
        rms = (0.5 * (x.square().mean(1, True) + anchors.square().mean(1, True))).sqrt()
        self.units = rms.clamp_min(1e-5) * math.sqrt(x.shape[-1])
        self.x, self.anchors = x / self.units, anchors / self.units
        y = (labels[:, :, None] == torch.arange(classes, device=x.device)).float()
        counts = y.sum(1)
        average = y.transpose(1, 2) / counts.clamp_min(1).unsqueeze(2)
        centers = average @ self.x
        mean = self.x.mean(1, True)
        guard = self.anchors.mean(1, True)
        contrasts = centers - mean
        separation = length(contrasts)
        self.directions = (
            unit(contrasts),
            unit(mean).expand_as(contrasts),
            unit(guard).expand_as(contrasts),
        )
        within = self.x - y @ centers
        self.maps = (scatter(contrasts), scatter(within), scatter(self.anchors))
        # The network programs in dimensionless units. No inversion, solve or
        # label-dependent baseline is added to the predicted weight change.
        self.gap = (average @ gaps.unsqueeze(-1)).clamp_min(0) + 1
        self.scale = self.gap / separation.clamp_min(0.03)
        d = self.directions[0]
        self.features = torch.stack(
            [
                counts.log1p() / 5,
                torch.full_like(counts, math.log(classes) / 4),
                torch.full_like(counts, math.log(x.shape[-1]) / 7),
                self.gap.squeeze(-1).log() / 4,
                separation.squeeze(-1),
                length(centers).squeeze(-1),
                length(mean).squeeze(-1).expand_as(counts),
                length(guard).squeeze(-1).expand_as(counts),
                (d * unit(mean)).sum(-1),
                (d * unit(guard)).sum(-1),
                *((d * (d @ m)).sum(-1) for m in self.maps),
                (d @ self.anchors.transpose(1, 2)).square().mean(-1).sqrt(),
                (d @ within.transpose(1, 2)).square().mean(-1).sqrt(),
                (unit(mean) * unit(guard)).sum(-1).expand_as(counts),
            ],
            -1,
        )

    def execute(self, code):
        """An eight-line vector program per output row, no Python evaluation."""
        if code.shape != (*self.features.shape[:2], STEPS, len(OPS)):
            raise ValueError("invalid program dimensions")
        w = prev = torch.zeros_like(self.directions[0])
        for line in code.unbind(2):
            inputs = (w, prev, *self.directions, *(w @ m for m in self.maps))
            prev, w = w, (line.unsqueeze(-1) * torch.stack(inputs, 2)).sum(2)
        return w * self.scale / self.units


class Writer(nn.Module):
    """Continuous observations and signed instructions replace the text I/O for this task."""

    def __init__(self, backbone):
        super().__init__()
        self.core = backbone.float().requires_grad_(False)
        self.core.blk[-1].requires_grad_(True)
        width = self.core.token_embd.weight.shape[1]
        self.observe = nn.Linear(FEATURES, width)
        self.position = nn.Parameter(torch.randn(STEPS, width) * 0.2)
        self.emit = nn.Linear(width, len(OPS))
        nn.init.normal_(self.emit.weight, std=0.001)
        nn.init.zeros_(self.emit.bias)

    def forward(self, features):
        x = self.observe(features.flatten(0, 1))[:, None] + self.position
        x = 0.05 * F.normalize(x, dim=-1) * math.sqrt(x.size(-1))
        for layer in self.core.blk:
            x = layer(x, self.core.cos[:STEPS], self.core.sin[:STEPS])
        code = self.emit(F.normalize(x, dim=-1) * math.sqrt(x.size(-1)))
        return (1.5 * torch.tanh(code)).view(*features.shape[:2], STEPS, len(OPS))

    def parameters_to_save(self):
        return {
            k: p.detach().cpu().contiguous() for k, p in self.named_parameters() if p.requires_grad
        }


def load_core(build, tokenizer, device):
    controller = Controller(build, tokenizer, device)
    if controller.meta["recipe"] != "format-restarts":
        raise ValueError("expected MS-100M format-restarts")
    return Writer(controller.model).to(device), controller.meta


def load_writer(build, tokenizer, folder, device):
    from safetensors.torch import load_file

    report = json.loads((folder / "training.json").read_text())
    torch.manual_seed(report["seed"])
    model, meta = load_core(build, tokenizer, device)
    if meta != report["controller"]:
        raise ValueError("writer and backbone do not match")
    tensors = load_file(folder / "writer.safetensors")
    targets = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if tensors.keys() != targets.keys():
        raise ValueError("unexpected trainable tensors")
    with torch.no_grad():
        for key, param in targets.items():
            t = tensors[key]
            if t.shape != param.shape or t.dtype != param.dtype or not torch.isfinite(t).all():
                raise ValueError("invalid writer parameter")
            param.copy_(t)
    return model.eval(), report


@torch.no_grad()
def fixed_program(model, device):
    """Mean code on generated development tasks; never look at the test subjects."""
    rng = torch.Generator().manual_seed(246813)
    tapes = []
    for width, classes in [(48, 4), (96, 8), (128, 16)]:
        x, y, gaps, guard, _, _ = synthetic(rng, 64 // classes, width, classes, device)
        tapes.append(model(Operands(x, y, gaps, guard, classes).features).flatten(0, 1))
    return torch.cat(tapes).mean(0)


def synthetic(generator, batch, width, classes, device):
    """Random frozen nonlinear feature maps. No evaluation prompts, activations or facts."""

    def normal(*shape):
        return torch.randn(batch, *shape, generator=generator)

    def noise():
        return torch.rand(batch, 1, 1, generator=generator)

    centers = normal(classes, width)
    common = (noise() * 4) * normal(1, width)
    common_guard = common * noise() + normal(1, width)
    jitter = noise() * 1.25 + 0.1
    project = normal(width, width) / math.sqrt(width)
    stretch = (normal(1, width) * 0.8).exp()
    y = torch.arange(classes).repeat_interleave(6).expand(batch, -1)
    protect = normal(32, width) + common_guard
    all_states = torch.cat(
        [
            centers[:, y[0]] + common + jitter * normal(classes * 6, width),
            centers[:, y[0]] + common + jitter * normal(classes * 6, width),
            protect,
            normal(32, width) + common_guard,
        ],
        1,
    )
    hidden = (torch.tanh(all_states @ project / 2) + 0.3 * all_states) * stretch
    x, query, guard, test_guard = hidden.split([classes * 6, classes * 6, 32, 32], 1)
    gaps = (noise() * 18 + 2 + 2 * normal(classes * 6, 1)).squeeze(-1).clamp_min(0)
    return [t.to(device) for t in (x, y, gaps, guard, query, test_guard)]


def structured(generator, batch, width, classes, device):
    """Simulate word pieces and a shared stop token under correlated prompt variants."""

    def normal(*shape):
        return torch.randn(batch, *shape, generator=generator)

    def rand():
        return torch.rand(batch, 1, 1, generator=generator)

    count = (classes - 1) // 2
    labels = torch.arange(classes - 1).reshape(2, count)
    labels = torch.cat([labels, torch.full((1, count), classes - 1)]).flatten()
    y = labels.repeat_interleave(8).expand(batch, -1)
    entity = normal(count, width).repeat(1, 3, 1)
    stage = normal(3, width).repeat_interleave(count, 1)
    style = (rand() * 3 + 0.5) * normal(1, width)
    signals = entity + normal(3 * count, width) + (0.5 + 2 * rand()) * stage
    jitter = rand() + 0.15

    def prompts():
        phrasing = normal(8, width).repeat(1, 3 * count, 1)
        return (
            style
            + signals.repeat_interleave(8, 1)
            + jitter * (phrasing + normal(y.shape[1], width))
        )

    def guards():
        near = style + stage[:, :1] + normal(24, width)
        text = normal(40, width) * 2 + normal(1, width)
        return torch.cat([near, text], 1)

    raw = torch.cat([prompts(), prompts(), guards(), guards()], 1)
    proj = normal(width, width) / math.sqrt(width)
    hidden = (torch.tanh(raw @ proj / 3) + 0.2 * raw) * (normal(1, width) * 1.2).exp()
    x, query, guard, test = hidden.split([y.size(1), y.size(1), 64, 64], 1)
    gaps = (rand() * 14 + 4 + 2 * normal(classes, 1)[:, y[0]]).squeeze(-1).clamp_min(1)
    return [t.to(device) for t in (x, y, gaps, guard, query, test)]


def objective(episode, delta, y, query, test_guard):
    # Only the editor is trained. Score its proposed weights on new activations.
    target = (y[:, :, None] == torch.arange(delta.size(1), device=y.device)).float()
    scores = (query @ delta.transpose(1, 2)) / episode.gap.transpose(1, 2)
    kept = (test_guard @ delta.transpose(1, 2)) / episode.gap.transpose(1, 2)
    missed = ((scores - 1.55).square() * target).sum(-1).mean()
    other = (scores.square() * (1 - target)).mean()
    return missed + 0.6 * other + 1.8 * kept.square().mean()


def train(args):
    from safetensors.torch import save

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    model, meta = load_core(args.build, args.tokenizer, args.device)
    model.train()
    opt = torch.optim.AdamW(
        [
            {"params": model.core.blk[-1].parameters(), "lr": 0.00003},
            {"params": [model.position, *model.observe.parameters()], "lr": 0.0004},
            {"params": model.emit.parameters(), "lr": 0.00012},
        ]
    )
    history = []
    started = time.monotonic()
    for step in range(args.steps):
        classes = (4, 8, 16, 8)[step % 4]
        width = (48, 96, 128)[step % 3]
        make = synthetic
        if args.structured and step % 5 != 0:
            classes += 1
            make = structured
        x, y, gaps, guard, query, test_guard = make(
            generator, max(4, 64 // classes), width, classes, args.device
        )
        state = Operands(x, y, gaps, guard, classes)
        opt.zero_grad(set_to_none=True)
        code = model(state.features)
        loss = objective(state, state.execute(code), y, query, test_guard)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step % 25 == 0 or step + 1 == args.steps:
            record = {"step": step + 1, "loss": loss.item(), "seconds": time.monotonic() - started}
            print(record, flush=True)
            history.append(record)
    weights = model.parameters_to_save()
    report = {
        "controller": meta,
        "seed": args.seed,
        "history": history,
        "structured": args.structured,
        "trainable": sum(p.numel() for p in weights.values()),
        "steps": args.steps,
    }
    with (args.out / "writer.safetensors").open("xb") as file:
        file.write(save(weights))
    with (args.out / "training.json").open("x") as file:
        json.dump(report, file, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    parser.add_argument("--steps", type=int, default=350)
    parser.add_argument("--seed", type=int, default=79121)
    parser.add_argument("--structured", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    args.out.mkdir(parents=True)
    train(args)
