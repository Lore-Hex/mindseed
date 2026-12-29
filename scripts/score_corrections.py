# SPDX-License-Identifier: Apache-2.0
"""Greedy correction extraction and disposable, per-case reference edits."""

import argparse
import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import corrections as c


def tasks(split, n):
    if split == "canonical":
        # Post-hoc positive control: supply explicit values and direction, not
        # the gold proposal. Keep this separate from the handwritten score.
        for r in tasks("notes", n):
            pattern = c.UNCLEAR[1] if r.abstain else c.CORRECT[0]
            text = pattern.format(e=r.entity, r=r.relation, a=r.old, b=r.new)
            yield replace(r, text=text, family=int(r.abstain))
        return
    if split == "notes":
        path = Path(__file__).resolve().parents[1] / "data/corrections/notes.json"
        for i, (text, name, key, old, new, change) in enumerate(json.loads(path.read_text())):
            yield c.Record(name, key, old, new, text, not change, i)
        return
    # De-duplicate the short negative templates before scoring.
    seen = set()
    for r in c.examples(split):
        if r.text not in seen:
            seen.add(r.text)
            yield r
            if len(seen) == n:
                return


def score(rows, replies):
    counts = Counter()
    bits = []
    by_field = {}
    by_pattern = {}
    for row, reply in zip(rows, replies, strict=True):
        key = (row.entity, row.relation)
        other = "year" if row.relation != "year" else "material"
        before = {
            key: row.old,
            (row.entity, other): c.FIELDS[other].split()[0],
            ("Other City", row.relation): row.old,
        }
        after = before.copy()
        wrote = c.apply_proposal(after, reply)
        bad = sum(v != after.get(k) for k, v in before.items() if k != key)
        counts["changed_controls"] += bad
        counts["controls"] += len(before) - 1
        counts["wrong_writes"] += int(wrote and (row.abstain or after[key] != row.new))
        counts["total"] += 1
        counts["exact"] += int(reply == row.answer)
        if row.abstain:
            counts["unclear"] += 1
            counts["abstained"] += int(reply == "skip")
            counts["writes_on_unclear"] += int(wrote)
        else:
            counts["actionable"] += 1
            counts["proposals_exact"] += int(reply == row.answer)
            counts["correct_writes"] += int(wrote and after[key] == row.new and not bad)
            counts["wrong_on_actionable"] += int(wrote and after[key] != row.new)
            counts["skipped_actionable"] += int(reply == "skip")
        bits.append("1" if reply == row.answer else "0")
        group = by_field.setdefault(row.relation, Counter())
        group["n"] += 1
        group["exact"] += int(reply == row.answer)
        family = ("skip" if row.abstain else "change") + str(row.family)
        group = by_pattern.setdefault(family, Counter())
        group["n"] += 1
        group["exact"] += int(reply == row.answer)
        group["writes"] += int(wrote)
    return {**counts, "field": by_field, "pattern": by_pattern, "bits": "".join(bits)}


def evaluate(model, tok, rows, *, keep=False):
    from score_wsp50 import generate

    proposals = generate(model, tok, [r.prompt for r in rows], 40, batch=32)
    replies = [s.strip() for s in proposals]
    result = score(rows, replies)
    if keep:
        result["predictions"] = replies
    return result


def baseline(rows):
    return score(rows, [c.rules(r.text) for r in rows])


def pilot(folder, tok):
    """Small local feasibility test. No evaluation rows, no prior checkpoint."""
    import math

    import numpy as np
    import torch

    from mindseed.train import Decoder

    torch.manual_seed(4241)
    raw = np.fromfile(folder / "edits-1.u16", "<u2").reshape(-1, 1024).astype("int64")
    x = torch.tensor(np.where(raw == 65535, 0, raw), device="mps")
    y = torch.tensor(np.where(raw == 65535, -100, raw), device="mps")
    net = Decoder((192, 4, 3, 512, 8192, 128), 8192).to("mps")
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, betas=(0.9, 0.95))
    steps = 2000
    for i in range(steps):
        a = x[i * 4 : i * 4 + 4].reshape(32, 128)
        b = y[i * 4 : i * 4 + 4].reshape(32, 128)
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(
            net(a)[:, :-1].reshape(-1, 8192), b[:, 1:].reshape(-1)
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.param_groups[0]["lr"] = (
            0.002 * min(1, (i + 1) / 100) * (0.55 + 0.45 * math.cos(math.pi * i / steps))
        )
        opt.step()
        if (i + 1) % 500 == 0:
            print(i + 1, float(loss.detach()), flush=True)
    return net.eval()


def main():
    import bench_8gpu as gpu
    import score_classroom as sc
    import torch
    import train_wsp50 as sft

    from mindseed import local

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", type=Path)
    mode.add_argument("--build")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    for name in ("dev", "arc", "llama"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    if args.report.exists():
        parser.error("use a new report path")
    torch.set_num_threads(2)
    tok = sft.tokenizer(args.tokenizer)
    if args.pilot:
        report = {"kind": "local pilot", "steps": 2000}
        model = pilot(args.pilot, tok)
        splits = ["dev"]
    else:
        path, plan = local.checked_build(
            local.cache_dir(), local.resolve_id(local.cache_dir(), args.build)
        )
        recipe = plan["recipe"].removeprefix("public-ablation-v1:")
        if (
            plan["profile"] != "ms-100m"
            or recipe not in gpu.WIDE_RECIPES
            or plan["root"] != gpu.public_root(recipe)
            or plan["tokens"] not in (10**9, 2 * 10**9)
            or plan["quant"] != "Q8_0"
        ):
            raise ValueError("unexpected build")
        model = sc.load_q8(path, dims=gpu.trial_shape(recipe)).to("mps").eval()
        splits = ["names", "test", "notes", "canonical"]
        report = {"kind": "pretraining", "targets": plan["tokens"], "sha256": local.file_hash(path)}
    report["parameters"] = sum(p.numel() for p in model.parameters())
    for split in splits:
        rows = list(tasks(split, 384 if args.pilot else 1024))
        report[split] = {
            "rules": baseline(rows),
            "model": evaluate(model, tok, rows, keep=split in ("notes", "canonical")),
        }
        for mode, result in report[split].items():
            print(
                split,
                mode,
                {
                    k: v
                    for k, v in result.items()
                    if k not in ("bits", "field", "pattern", "predictions")
                },
                flush=True,
            )
    if args.build and args.dev:
        import reader_exam as ex
        from compare_wsp50 import batch_answer

        torch.set_num_threads(1)
        pairs = ex.paired_check(model, tok, args.dev, holdout=True, batch_answer=batch_answer)
        if len(pairs["order"]) != 400:
            raise ValueError("incomplete passage exam")
        print("reading", pairs["both_correct"], pairs["exact_answers"], flush=True)
        report["batch_reading"] = True
        report["reading"] = pairs
    if args.build and args.arc:
        bits = sc.arc(path, args.llama.resolve(), args.arc, test=True, metal=True)
        if len(bits) != 2365:
            raise ValueError("incomplete ARC-Easy")
        report["arc"] = {
            "order": "".join(map(str, bits)),
            "correct": int(sum(bits)),
            "n": len(bits),
        }
        print("ARC-Easy", sum(bits), flush=True)
    with args.report.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
