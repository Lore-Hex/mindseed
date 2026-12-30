# SPDX-License-Identifier: Apache-2.0
"""Matched last-failure vs full-history trials with identical private MS-100M drafts."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import circuit_search as search
import dial_writer as dial
import revise_machine as rev
from machine_witness import canonical_minimal
from revise_machine import im, spec


def cases(depth, count, seed):
    """Require the full 2**depth states; exclude behaviorally duplicate machines."""
    rng = torch.Generator().manual_seed(seed)
    held = im.split(True)[1]
    keys = set()
    groups = []
    for _ in range(100):
        if depth:
            parts = held[torch.randint(len(held), (2048, depth), generator=rng)]
            targets = search.cascade(parts)
        else:
            targets = dial.sample(rng, 2048, held=True)
            parts = targets
        for i, table in enumerate(targets.tolist()):
            key = canonical_minimal(table)
            if key is not None and key not in keys:
                keys.add(key)
                groups.append(parts[i].clone())
                if len(groups) == count:
                    return torch.stack(groups)
    raise ValueError("insufficient distinct minimal targets")


def summarize(draft, targets, proposal, render, args):
    report = {}
    for history, confidence in (
        ((False, False), (True, False), (False, True), (True, True))
        if args.confidence
        else ((False, False), (True, False))
    ):
        start = time.monotonic()
        _, _, result = search.run(
            draft,
            targets,
            proposal,
            render,
            args.device,
            history=history,
            width=args.width,
            rounds=args.rounds,
            confidence=confidence,
        )
        result["seconds"] = time.monotonic() - start
        tag = ("history" if history else "latest") + ("_confidence" if confidence else "")
        report[tag] = result
        print(tag, [r["exact"] for r in result["curve"]], flush=True)
    return report


@torch.no_grad()
def main(args):
    torch.set_num_threads(4)
    base, meta = im.m.load_core(args.build, args.tokenizer, args.device)
    core = base.core
    report = {
        "source": meta,
        "seed": args.seed,
        "rounds": args.rounds,
        "width": args.width,
        "localize": args.localize,
        "results": {},
    }
    results = report["results"]

    def benchmark(name, weights, targets, repair):
        print(name, len(targets), flush=True)

        def propose(*a):
            return search.alternatives(repair, *a, localize=args.localize)

        results[name] = {
            "count": len(targets),
            **summarize(weights, targets, propose, search.visible, args),
        }

    if args.initial:
        trace = rev.restore(im.Inducer(core).to(args.device), args.initial, args.build, "trace")
        held = im.split(True)[1]
        weights = torch.cat(
            [trace(t.to(args.device)).cpu() for t in im.demonstrations(held).split(256)]
        )
        repair = rev.load_repair(core, args.repair, args.build, args.device)
        benchmark("trace", weights[:, None], held, repair)

    if args.english:
        reader, varied = rev.load_language(core, args.english, args.build, args.device)
        enc = spec.encode(
            core, spec.tokenizer(args.tokenizer), spec.clauses()[:96], args.device, lexical=varied
        )
        trials = []
        for depth in (2, 3):
            parts = cases(depth, args.count, args.seed + depth)
            rng = torch.Generator().manual_seed(args.seed + depth + 20)
            docs = spec.documents(parts.flatten(0, 1), None, rng)
            weights = torch.cat([reader(enc[d.to(args.device)]).cpu() for d in docs.split(256)])
            trials.append((depth, weights.reshape(args.count, depth, 98), search.cascade(parts)))
        repair = rev.load_repair(core, args.repair, args.build, args.device)
        for depth, weights, targets in trials:
            benchmark(f"cascade_{depth}", weights, targets, repair)

    if args.dial:
        reader = rev.restore(dial.DialWriter(core).to(args.device), args.dial, args.build, "dial")
        rng = torch.Generator().manual_seed(args.seed + 20)
        targets = cases(0, args.count, args.seed)
        for name, styles in [("known", dial.TRAIN), ("reworded", (6, 7))]:
            docs, _ = dial.documents(targets, rng, len(styles))
            enc = spec.encode(
                core,
                spec.tokenizer(args.tokenizer),
                dial.sentences(styles),
                args.device,
                lexical=True,
            )
            raw = torch.cat([reader(enc[d.to(args.device)])[2].cpu() for d in docs.split(256)])
            head = dial.DialSearch(reader)
            draft = raw.reshape(len(raw), 1, -1)
            pred = head.render(draft)
            exact = sum(x is None for x in search.failures(pred, targets))
            results[name] = {
                "count": len(targets),
                "exact": exact,
                "identical": int((targets == pred).flatten(1).all(1).sum()),
            }
            print(name, results[name], flush=True)
            for history in (False, True):
                _, ok, result = search.run(
                    draft,
                    targets,
                    head.propose,
                    head.render,
                    args.device,
                    history=history,
                    width=args.width,
                    rounds=args.rounds,
                )
                results[name]["history" if history else "latest"] = result
                print(name, history, int(ok.sum()))

    with args.report.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    for key in ("initial", "repair", "english", "dial"):
        p.add_argument("--" + key, type=Path)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--seed", type=int, default=983702)
    p.add_argument("--count", type=int, default=2048)
    p.add_argument("--width", type=int, default=6)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--confidence", action="store_true")
    p.add_argument("--localize", action="store_true")
    args = p.parse_args()
    if (
        args.report.exists()
        or not (args.initial or args.english or args.dial)
        or not 1 <= args.count <= 16384
    ):
        p.error("need at least one writer, valid count and fresh paths")
    if (args.initial or args.english) and not args.repair:
        p.error("missing --repair")
    if not 0 <= args.rounds <= 16 or not (3 if args.english else 1) <= args.width <= 16:
        p.error("choose 0-16 rounds and 1-16 proposals (at least three for cascades)")
    main(args)
