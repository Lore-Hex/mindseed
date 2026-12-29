# SPDX-License-Identifier: Apache-2.0
"""MS-50M research benchmark. No provisioning, checkpoint output, or private inputs."""
import argparse
import itertools
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_reader as reader
import reader_exam

from mindseed import local, mix

WIDTH = reader.WIDTH
TOTAL = sum(mix.TARGETS.values())
GLOBAL_ROWS = 128
WORLD_SIZES = (1, 2, 4, 8)


def recipe(textbooks, overlay):
    """Factorial comparison: change the books and the QA examples independently."""
    targets = mix.TARGETS.copy()
    roots = {"education": mix.MS50_ROOT}
    if textbooks:
        import prepare_classroom

        spec = prepare_classroom.verify(textbooks, books_only=True)
        roots["textbooks"] = spec["root"]
        targets.pop("cosmopedia-v2")
        for name in ("textbooks", "khan"):
            targets[name] = spec["targets"][name]
    if overlay:
        targets[reader.QA] = reader.verify(overlay)[reader.QA]
        roots["squad2"] = reader.READER_ROOT
    targets[reader.WEB] += TOTAL - sum(targets.values())
    if not 0 < targets[reader.WEB] <= mix.TARGETS[reader.WEB]:
        raise ValueError("invalid web allocation")
    return targets, roots


def open_streams(args, targets):
    folders = {"textbooks": args.textbooks, "khan": args.textbooks, reader.QA: args.overlay}
    return {name: np.memmap(folders.get(name, args.base) / f"{name}.u16",
                            dtype="<u2", mode="r", shape=(n+1,))
            for name, n in targets.items()}


def schedule(targets, rows, late=True, *, halfway=False):
    """Shuffle once in 1024-target units, before changing context or world size."""
    source, starts, lengths = mix.windows(targets, WIDTH, 42)
    steps = math.ceil(len(source) / rows)
    cuts = (0, steps // 4, steps * 7 // 10, steps)
    if late and reader.QA in targets:
        # Only exchange full windows. Leave the final partial window in place.
        qa = sorted(targets).index(reader.QA)
        cut = (steps // 2 if halfway else cuts[2]) * rows
        early = np.flatnonzero(source[:cut] == qa)
        pool = np.flatnonzero((source[cut:] != qa) & (lengths[cut:] == WIDTH)) + cut
        other = np.random.default_rng(43).choice(pool, size=len(early), replace=False)
        for data in (source, starts, lengths):
            data[early], data[other] = data[other], data[early]
    pad = steps * rows - len(source)
    return cuts, tuple(np.pad(a, (0, pad)).reshape(steps, rows) for a in (source, starts, lengths))


def partition(plan, streams, rank, world):
    source, starts, lengths = (a[:, rank::world] for a in plan)
    data = np.zeros((*source.shape, WIDTH + 1), dtype=np.int16)
    for number, name in enumerate(sorted(streams)):
        indices = np.nonzero((source == number) & (lengths == WIDTH))
        # Bounded chunks avoid a multi-GB temporary when benchmarking just one GPU.
        windows = np.lib.stride_tricks.sliding_window_view(streams[name], WIDTH + 1)[::WIDTH]
        for first in range(0, len(indices[0]), 4096):
            part = tuple(idx[first:first+4096] for idx in indices)
            data[part] = windows[starts[part] // WIDTH]
        for i, j in zip(*np.nonzero((source == number) & (lengths < WIDTH) & (lengths > 0))):
            start, n = starts[i, j], lengths[i, j]
            data[i, j, :n+1] = streams[name][start:start+n+1]
    if data.min() < 0 or data.max() >= 8192:
        raise ValueError("invalid token ID")
    return data, lengths.copy()


def activate(model, layers, depth):
    """New residual blocks start as identity. Existing weights and optimizer state survive."""
    import torch

    with torch.no_grad():
        for block in layers[len(model.blk):depth]:
            block.attn_output.weight.zero_()
            block.ffn_down.weight.zero_()
    model.blk = torch.nn.ModuleList(layers[:depth])


def optimizers(model, muon, cuda):
    import torch

    adam, matrices = [], []
    for name, p in model.named_parameters():
        hidden = name.startswith("blk.") and p.ndim == 2
        (matrices if muon and hidden else adam).append(p)
    opts = [torch.optim.AdamW(adam, lr=0.0006, betas=(0.9, 0.95), weight_decay=0.1, fused=cuda)]
    if matrices:
        if not hasattr(torch.optim, "Muon"):
            raise ValueError("Muon trial needs a PyTorch version with torch.optim.Muon")
        opts.append(torch.optim.Muon(matrices, lr=0.0006, weight_decay=0.1,
                                     adjust_lr_fn="match_rms_adamw"))
    return opts


def run(args, rank, world, start):
    import sentencepiece as spm
    import torch
    import torch.distributed as dist

    from mindseed import train

    cuda = not args.cpu_smoke
    device = "cuda" if cuda else "cpu"
    rows = GLOBAL_ROWS if cuda else 4
    base = mix.load(args.base, mix.MS50_ROOT)
    tok = spm.SentencePieceProcessor(model_proto=mix.verify(args.base, base))
    targets, roots = recipe(args.textbooks, args.overlay)
    streams = open_streams(args, targets)
    cuts, plan = schedule(targets, rows, not args.shuffle)
    if args.cpu_smoke or args.steps_per_stage:
        count = 1 if args.cpu_smoke else args.steps_per_stage
        if count > min(np.diff(cuts)):
            raise ValueError("too many sampled steps")
        indices = np.concatenate([np.arange(i, i+count) for i in cuts[:-1]])
        if args.cpu_smoke and args.overlay:
            # Exercise at least one real QA record in the short local check.
            indices[-1] = np.nonzero(plan[0][cuts[2]:] == sorted(targets).index(reader.QA))[0][0] + cuts[2]
        plan = tuple(a[indices] for a in plan)
        cuts = (0, count, count*2, count*3)
    data, lengths = partition(plan, streams, rank, world)
    expected = plan[2].sum(1).tolist()
    sample_count = torch.from_numpy(lengths.sum(1)).to(device)
    if world > 1:
        dist.all_reduce(sample_count)
    if sample_count.tolist() != expected:
        raise ValueError("rank target counts disagree")
    data = torch.from_numpy(data).to(device)
    torch.manual_seed(42)
    model = train.Decoder(local.PROFILES["ms-50m"], 8192).to(device)
    layers = list(model.blk)
    opts = optimizers(model, args.muon, cuda)

    def clock():
        if cuda:
            torch.cuda.synchronize()
        return time.monotonic()

    if world > 1:
        dist.barrier()
    ready = clock()
    stages, consumed = [], 0
    for stage, (begin, end) in enumerate(itertools.pairwise(cuts)):
        initial = clock()
        depth = (6, 9, 12)[stage] if args.grow else 12
        length = (256, 512, 1024)[stage] if args.progressive else WIDTH
        activate(model, layers, depth)
        params = list(model.parameters())
        sizes = [p.numel() for p in params]
        flat = torch.empty(sum(sizes), device=device)
        for p, grad in zip(params, flat.split(sizes), strict=True):
            p.grad = grad.view_as(p)
        loss_sum = torch.zeros((), device=device)
        tokens = 0
        for step in range(begin, end):
            flat.zero_()
            batch = data[step].long()
            x, y = batch[:, :-1], batch[:, 1:]
            if expected[step] != rows * WIDTH:
                valid = torch.from_numpy(lengths[step]).to(device)
                y = y.masked_fill(torch.arange(WIDTH, device=device) >= valid[:, None], -100)
            for inputs, labels in zip(x.split(16), y.split(16), strict=True):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
                    logits = model(inputs.reshape(-1, length))
                    loss = torch.nn.functional.cross_entropy(
                        logits.flatten(0, 1), labels.reshape(-1), reduction="sum")
                (loss / expected[step]).backward()
                loss_sum.add_(loss.detach())
            if world > 1:
                dist.all_reduce(flat)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scale = min(1., (step+1)/min(128, cuts[-1]), (cuts[-1]-step)/(.2*cuts[-1]))
            for opt in opts:
                for group in opt.param_groups:
                    group["lr"] = 0.0006 * scale
                opt.step()
            tokens += expected[step]
            if args.seconds:
                # Rank zero owns the clock, never let one rank leave a collective early.
                limit = args.seconds * (end-begin) / cuts[-1]
                stop = torch.tensor(int(clock()-initial >= limit), device=device)
                if world > 1:
                    dist.broadcast(stop, src=0)
                if stop.item():
                    break
        if world > 1:
            dist.all_reduce(loss_sum)
        mean = loss_sum.item() / tokens
        if not math.isfinite(mean):
            raise ValueError("non-finite training loss")
        stages.append({"depth": depth, "context": length, "targets": tokens,
                       "seconds": clock()-initial, "nats": mean})
        consumed += tokens
    elapsed = clock() - ready
    if not (args.cpu_smoke or args.steps_per_stage or args.seconds) and consumed != TOTAL:
        raise ValueError("incomplete training")
    if rank == 0:
        bank = train.evaluation_bank(args.base, device, digest=base["heldout_sha256"], vocab_size=8192)
        with torch.inference_mode():
            heldout = train.evaluate(model, bank)
            manuals = reader_exam.evaluate(model, tok)
            dev = reader_exam.reading_test(model, tok, args.dev) if args.dev else None
        seconds = clock() - start
        print(json.dumps({
            "device": device, "world": world, "targets": consumed, "full": consumed == TOTAL,
            "sources": roots, "allocations": targets,
            "muon": args.muon, "shuffled": args.shuffle, "stages": stages, "heldout": heldout,
            "manuals": manuals, "dev": dev, "train_seconds": elapsed, "process_seconds": seconds,
            "targets_per_second": consumed / elapsed,
            "estimated_process_usd": seconds*args.node_hour/3600 if args.node_hour else None,
        }, allow_nan=False), flush=True)


if __name__ == "__main__":
    start = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("--overlay", type=Path)
    p.add_argument("--textbooks", type=Path, help="use only the pinned Classroom books and Khan")
    p.add_argument("--dev", type=Path)
    p.add_argument("--node-hour", type=float, help="USD per hour for the entire rented node")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--cpu-smoke", action="store_true")
    mode.add_argument("--check-data", action="store_true")
    mode.add_argument("--steps-per-stage", type=int)
    mode.add_argument("--seconds", type=float, help="matched training time, checked between updates")
    for flag in ("progressive", "grow", "muon", "shuffle"):
        p.add_argument("--"+flag, action="store_true")
    args = p.parse_args()
    if args.progressive and args.shuffle and args.overlay:
        p.error("use fixed 1024 contexts when shuffling QA; never split records")
    if args.check_data:
        mix.verify(args.base, mix.load(args.base, mix.MS50_ROOT))
        targets, roots = recipe(args.textbooks, args.overlay)
        cuts, plan = schedule(targets, GLOBAL_ROWS, not args.shuffle)
        streams = open_streams(args, targets)
        for i, name in enumerate(sorted(targets)):
            selected = plan[0] == i
            if (plan[2][selected].sum() != targets[name] or streams[name].max() >= 8192
                    or not np.array_equal(np.sort(plan[1][selected & (plan[2] > 0)]),
                                          np.arange(0, targets[name], WIDTH))):
                raise ValueError(f"coverage failure: {name}")
        for n in WORLD_SIZES:
            for rank in range(n):
                partition(tuple(a[-2:] for a in plan), streams, rank, n)
        print(json.dumps({"sources": roots, "targets": targets, "steps": cuts[-1],
                          "last_batch": int(plan[2][-1].sum())}))
        sys.exit(0)
    for value in (args.node_hour, args.steps_per_stage, args.seconds):
        if value is not None and not (math.isfinite(value) and value > 0):
            p.error("budgets must be positive and finite")
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    if (world not in WORLD_SIZES or int(os.environ.get("RANK", "0")) != rank
            or not 0 <= rank < world or (args.cpu_smoke and world != 1)):
        p.error("expected a single node with 1/2/4/8 GPUs or one CPU process")

    import torch
    import torch.distributed as dist

    if args.cpu_smoke:
        torch.set_num_threads(4)
    else:
        torch.cuda.set_device(rank)
        if world > 1:
            dist.init_process_group("nccl")
    try:
        run(args, rank, world, start)
    finally:
        if world > 1:
            dist.destroy_process_group()
