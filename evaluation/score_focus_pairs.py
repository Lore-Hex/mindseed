# SPDX-License-Identifier: Apache-2.0
"""Run the independent Focus challenge with the same scoring as the blind trial."""

import argparse
import json
import os
from pathlib import Path

import check_unseen
import focus_generalization
import score_unseen
import unseen_rules
from score_unseen import pack, s

SEED = 572181609039
RECIPES = (s.gpu.FOCUS, s.gpu.ANCHOR, s.gpu.BOUNDARY)


def exam(seed):
    rows = list(focus_generalization.items(seed))
    if len(rows) != 400 or len({row[k] for row in rows for k in "ab"}) != 800:
        raise ValueError("wrong count or duplicate prompts")
    return rows


def run(args):
    args.out.mkdir(exist_ok=False)
    args.seed = SEED
    rows = exam(args.seed)
    sha = pack.digest(pack.canonical(rows))
    reports = []
    for name in RECIPES:
        base = args.cache / name.removeprefix("format-")
        data = check_unseen.check(base / "build" / name, SEED, make_exam=exam)
        print(name, len(data["matching_prompts"]), "prompt overlaps", flush=True)
        reports.append(data)
    (args.out / "overlap.json").write_bytes(pack.canonical(reports))
    score_unseen.score(args, make_exam=exam, candidate=s.gpu.FOCUS)
    results = {}
    for name in RECIPES:
        model = json.loads((args.out / (name + ".json")).read_bytes())
        if model["exam_sha256"] != sha or model["recipe"] != name:
            raise ValueError("wrong prediction file")
        results[name] = model
    guesses = {name: result["predictions"] for name, result in results.items()}
    report = unseen_rules.compare(rows, guesses)
    (args.out / "report.json").write_bytes(pack.canonical(report))
    for name in RECIPES:
        print(name, report["models"][name]["overall"])


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("receipts", type=Path, nargs=3)
    p.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    run(p.parse_args())
