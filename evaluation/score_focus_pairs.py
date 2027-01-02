# SPDX-License-Identifier: Apache-2.0
"""Run controlled premise-change comparisons with the original blind scoring rule."""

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
HINGE = ("hinge", "retest05", "invariant")


def exam(seed):
    if seed == 72460231353:
        from transfer06 import items
    elif seed == 71245017899:
        from transfer05 import items
    elif seed == 162943827501:
        from transfer04 import items
    elif seed == 851973062741:
        from transfer03 import items
    else:
        items = focus_generalization.items
    rows = list(items(seed))
    if len(rows) != 400 or len({row[k] for row in rows for k in "ab"}) != 800:
        raise ValueError("wrong count or duplicate prompts")
    return rows


def invariant_exam(seed):
    from transfer06 import invariants

    rows = list(invariants(seed))
    if len(rows) != 400 or any(r["i"] != r["j"] or r["a"] == r["b"] for r in rows):
        raise ValueError("invalid invariant exam")
    return rows


def stable_scores(rows, predictions):
    result = {}
    for name, pairs in predictions.items():
        flips = correct = 0
        for row, (a, b) in zip(rows, pairs, strict=True):
            flips += a != b
            correct += a == b == row["i"]
        result[name] = {
            "overall": {"false_flips": flips, "both_correct": correct, "n_pairs": len(rows)}
        }
    return {"models": result}


def labeled_exam(seed):
    """Post-hoc format check. No changed choices, question text, priors or answer keys."""
    rows = exam(seed)
    for row in rows:
        suffix = row["a"].rpartition(". ")[2]
        if not suffix.endswith("?\nAnswer:") or row["b"].rpartition(". ")[2] != suffix:
            raise ValueError("not a shared final question")
        for side in ("a", "b"):
            context, sep, _ = row[side].rpartition(". ")
            if not sep:
                raise ValueError("missing context")
            row[side] = context + ".\n\nQuestion: " + suffix
    return rows


def run(args):
    recipes = RECIPES if args.trial == "focus" else (s.gpu.REASON, *RECIPES)
    make_exam = exam
    if args.trial == "labeled":
        recipes = (s.gpu.REASON, s.gpu.FOCUS)
        make_exam = labeled_exam
    if args.trial in ("clarity", "retest"):
        recipes = (s.gpu.CLARITY, s.gpu.REASON, *RECIPES)
    if args.trial in ("density", "retest04"):
        recipes = (s.gpu.DENSITY, s.gpu.CLARITY, s.gpu.REASON, *RECIPES)
    if args.trial in HINGE:
        recipes = (s.gpu.HINGE, s.gpu.DENSITY, s.gpu.CLARITY, s.gpu.REASON, *RECIPES)
        if args.trial == "invariant":
            make_exam = invariant_exam
            args.assignment_margins = False
    if len(args.receipts) != len(recipes):
        raise ValueError("need one receipt per checkpoint")
    args.out.mkdir(exist_ok=False)
    args.seed = 851973062741 if args.trial in ("transfer", "labeled", "retest") else SEED
    if args.trial in ("clarity", "retest04"):
        args.seed = 162943827501
    elif args.trial in ("density", "retest05"):
        args.seed = 71245017899
    elif args.trial in ("hinge", "invariant"):
        args.seed = 72460231353
    rows = make_exam(args.seed)
    sha = pack.digest(pack.canonical(rows))
    reports = []
    for name in recipes:
        base = args.cache / name.removeprefix("format-")
        data = check_unseen.check(base / "build" / name, args.seed, make_exam=make_exam)
        if args.trial in ("density", "retest04", *HINGE) and data["matching_prompts"]:
            raise ValueError(f"training overlap for {name}")
        print(name, len(data["matching_prompts"]), "prompt overlaps", flush=True)
        reports.append(data)
    (args.out / "overlap.json").write_bytes(pack.canonical(reports))
    score_unseen.score(args, make_exam=make_exam, candidate=recipes[0], controls=recipes[1:])
    results = {}
    for name in recipes:
        model = json.loads((args.out / (name + ".json")).read_bytes())
        if model["exam_sha256"] != sha or model["recipe"] != name:
            raise ValueError("wrong prediction file")
        results[name] = model
    guesses = {name: result["predictions"] for name, result in results.items()}
    grade = stable_scores if args.trial == "invariant" else unseen_rules.compare
    report = grade(rows, guesses)
    (args.out / "report.json").write_bytes(pack.canonical(report))
    for name in recipes:
        print(name, report["models"][name]["overall"])


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("receipts", type=Path, nargs="+")
    p.add_argument(
        "--trial",
        choices=(
            "focus",
            "repeat",
            "transfer",
            "labeled",
            "clarity",
            "retest",
            "density",
            "retest04",
            *HINGE,
        ),
        default="focus",
    )
    p.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    p.add_argument(
        "--assignment-margins", action="store_true", help="Log the post-hoc paired score diagnostic"
    )
    run(p.parse_args())
