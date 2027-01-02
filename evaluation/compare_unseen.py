# SPDX-License-Identifier: Apache-2.0
"""Blind handoff and independently reproducible scoring of the same predictions."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_unseen as scoring
import unseen_rules

MODELS = {"blind", "anchor", "boundary"}
ALIASES = ("alpha", "beta", "gamma")


def verified(files):
    models = {}
    for path in files:
        result = json.loads(path.read_bytes())
        name = result["recipe"].removeprefix("format-").removesuffix("1b")
        if name in models or name not in MODELS:
            raise ValueError("expected exactly one of each model")
        models[name] = result
    if set(models) != MODELS:
        raise ValueError("incomplete set")
    seed = models["blind"]["seed"]
    rows = scoring.exam(seed)
    digest = scoring.pack.digest(scoring.pack.canonical(rows))
    for result in models.values():
        if result["seed"] != seed or result["exam_sha256"] != digest:
            raise ValueError("inconsistent test")
    if len({result["sha256"] for result in models.values()}) != 3:
        raise ValueError("repeated checkpoint")
    return rows, models


def anonymize(models, order):
    if len(order) != 3 or set(order) != MODELS:
        raise ValueError("bad model permutation")
    return {
        "seed": models["blind"]["seed"],
        "predictions": {
            alias: models[name]["predictions"] for alias, name in zip(ALIASES, order, strict=True)
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs=3, type=Path)
    p.add_argument("--order", nargs=3, choices=sorted(MODELS))
    p.add_argument(
        "--check",
        type=Path,
        help="Compare the independent grader's anonymous report before unblinding",
    )
    args = p.parse_args()
    rows, models = verified(args.files)
    if args.order:
        handoff = anonymize(models, args.order)
        if not args.check:
            print(json.dumps(handoff, separators=(",", ":")))
            return
        check = json.loads(args.check.read_bytes())
        if unseen_rules.compare(rows, handoff["predictions"]) != check:
            raise ValueError("independent result differs")
    elif args.check:
        p.error("--check requires --order")
    result = unseen_rules.compare(rows, {n: r["predictions"] for n, r in models.items()})
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
