# SPDX-License-Identifier: Apache-2.0
"""Rescore the shared loss bank, excluding the union of exact training overlaps."""

import argparse
import json
from pathlib import Path

import check_unseen as check
import numpy as np
from score_unseen import local, pack, s

from mindseed import dataset

PIN = "53aa347f1656ad059abe0571ed7b297e03ab7b2c747ea6d8a423194a82852dd2"
TRIALS = (s.gpu.ANCHOR, s.gpu.BOUNDARY, s.gpu.FOCUS, s.gpu.REASON, s.gpu.CLARITY)


def overlap(folder, name, filters):
    hits = set()
    for rank in range(s.gpu.GPUS):
        ids, counts = s.gpu.stage_cached(
            folder, {"root": s.gpu.public_root(name)}, rank, s.gpu.STEPS
        )
        for start in range(0, len(ids), 256):
            values = ids[start : start + 256, :, 1:].astype("<u2") % s.gpu.VOCAB
            values[np.arange(s.gpu.LENGTH) >= counts[start : start + 256, :, None]] = s.gpu.VOCAB
            hits.update(check.scan(values.reshape(-1, s.gpu.LENGTH), filters))
    return sorted(hits)


def screen(roots):
    bank = {}
    hits = {}
    for name, root in roots.items():
        folder = root / "build" / name
        raw = pack.limited(folder / "heldout.u16", 3 * 8 * 1025 * 2)
        if pack.digest(raw) != PIN:
            raise ValueError("inconsistent loss bank")
        if not bank:
            ids = np.frombuffer(raw, "<u2").reshape(3, 8, 1025)
            bank = {
                f"{key}/{i}": row
                for key, part in zip(dataset.SOURCES, ids, strict=True)
                for i, row in enumerate(part)
            }
            filters = check.index(bank)
        hits[name] = overlap(folder, name, filters)
        print(name, hits[name], flush=True)
    return bank, hits


def preflight(cache, name):
    if name not in s.gpu.SINGLE_RUNS or s.gpu.trial_budget(name) != 10**9:
        raise ValueError("expected a pinned billion-token trial")
    _, hits = screen({name: cache / name.removeprefix("format-")})
    if hits[name]:
        raise ValueError(f"training contains loss-bank text: {hits[name]}")


def run(cache, trials=TRIALS):
    import score_reading_billion as b
    import torch

    torch.set_num_threads(2)
    roots = {k: cache / k.removeprefix("format-") for k in trials}
    bank, hits = screen(roots)
    omitted = set().union(*hits.values())
    scores = {}
    model_cache = local.cache_dir()
    with torch.inference_mode():
        for name, root in roots.items():
            receipt = json.loads((root / (name + "-blocks") / (name + ".json")).read_bytes())
            path, plan = local.checked_build(
                model_cache, local.resolve_id(model_cache, receipt["build_id"])
            )
            if (
                receipt["recipe"] != name
                or plan["root"] != s.gpu.public_root(name)
                or plan["quant"] != "Q8_0"
                or local.file_hash(path) != receipt["sha256"]
            ):
                raise ValueError("wrong checkpoint")
            model = b.sc.load_q8(path, dims=s.gpu.trial_shape(name)).cpu().eval()
            losses = {}
            for key, row in bank.items():
                if key in omitted:
                    continue
                x = torch.tensor(row, dtype=torch.long)
                logits = model(x[None, :-1])[0].float()
                loss = torch.nn.functional.cross_entropy(logits, x[1:]).item()
                if not np.isfinite(loss):
                    raise ValueError("nonfinite loss")
                losses[key] = loss
            means = {
                src: float(np.mean([v for key, v in losses.items() if key.startswith(src + "/")]))
                for src in dataset.SOURCES
            }
            scores[name] = {"sha256": receipt["sha256"], "losses": losses, "means": means}
            print(name, means, flush=True)
            del model
    return {"heldout_sha256": PIN, "overlap": hits, "excluded": sorted(omitted), "models": scores}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument(
        "--include-density",
        action="store_true",
        help="also score Density on the same common clean rows",
    )
    parser.add_argument(
        "--include-hinge",
        action="store_true",
        help="also score Density and Hinge on the same common clean rows",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="rescore the five historical checkpoints")
    mode.add_argument("--check", metavar="RECIPE", help="fail before training on any exact overlap")
    args = parser.parse_args()
    if args.check is not None:
        preflight(args.cache, args.check)
        raise SystemExit(0)
    trials = TRIALS
    if args.include_density or args.include_hinge:
        trials = (*trials, s.gpu.DENSITY)
    if args.include_hinge:
        trials = (*trials, s.gpu.HINGE)
    data = run(args.cache, trials)
    with args.output.open("xb") as f:
        f.write(pack.canonical(data))
