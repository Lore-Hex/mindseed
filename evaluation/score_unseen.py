# SPDX-License-Identifier: Apache-2.0
"""Fixed, local-only counterfactual scoring on verified Q8 checkpoints."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "evaluation")]
import score_science as s
import unseen_rules

from mindseed import local, pack


def exam(seed):
    rows = list(unseen_rules.items(seed))
    if len(rows) != 1000 or len({r[k] for r in rows for k in ("a", "b")}) != 2000:
        raise ValueError("wrong count or repeated prompt")
    for row in rows:
        if (
            len(set(row["options"])) != 4
            or row["i"] == row["j"]
            or not all(0 <= row[k] < 4 for k in ("i", "j"))
            or not all(row[k].endswith("Answer:") for k in ("a", "b"))
        ):
            raise ValueError("invalid counterfactual")
    return rows


def prepare(tok, rows):
    # Labels are never passed to the model; priors and scoring are fixed.
    examples = [(r[k], r["options"], None) for r in rows for k in ("a", "b")]
    priors = [("Answer:", r["options"], None) for r in rows]
    actual = s.encode(tok, examples)
    prior = s.encode(tok, priors)
    for ids, n in actual + prior:
        if tok.unk_id() in ids:
            raise ValueError("unknown token")
    for i in range(len(rows)):
        for j in range(4):
            ids, n = prior[4 * i + j]
            for k in (0, 4):
                seq, m = actual[8 * i + k + j]
                if seq[m:] != ids[n:]:
                    raise ValueError("inconsistent token boundary")
        if actual[8 * i][0] == actual[8 * i + 4][0]:
            raise ValueError("unobservable edit")
    return actual, prior


def predict(model, work, device):
    values, priors = [s.likelihoods(model, block, device, batch=24) for block in work]
    adjusted = values - np.repeat(priors, 2, axis=0)
    ties = int(((adjusted == np.max(adjusted, axis=1, keepdims=True)).sum(axis=1) > 1).sum())
    return adjusted.argmax(axis=1).reshape(-1, 2).tolist(), ties, adjusted


def assignment_margins(rows, scores):
    """After prediction only: log odds of the gold pairing vs swapped pairing."""
    margins = []
    for row, (a, b) in zip(rows, scores.reshape(-1, 2, 4), strict=True):
        i, j = row["i"], row["j"]
        margins.append(float((a[i] - a[j]) - (b[i] - b[j])))
    return margins


def score(args, *, make_exam=exam, candidate=s.gpu.BLIND, controls=(s.gpu.ANCHOR, s.gpu.BOUNDARY)):
    import score_reading_billion as b
    import torch

    torch.set_num_threads(1)
    rows = make_exam(args.seed)
    digest = pack.digest(pack.canonical(rows))
    tok = b.tokenizer(args.cache / "ms-50m-1b/tokenizer.model")
    work = prepare(tok, rows)
    cache = local.cache_dir()
    for file in args.receipts:
        info = json.loads(file.read_bytes())
        path, plan = local.checked_build(cache, local.resolve_id(cache, info["build_id"]))
        name = info["recipe"]
        sha = local.file_hash(path)
        if (
            name not in {candidate, *controls}
            or plan["profile"] != "ms-100m"
            or plan["quant"] != "Q8_0"
            or plan["tokens"] != 10**9
            or info["targets"] != 10**9
            or plan["recipe"] != "public-ablation-v1:" + name
            or plan["root"] != s.gpu.public_root(name)
            or info["sha256"] != sha
        ):
            raise ValueError("wrong trial")
        model = b.sc.load_q8(path, dims=s.gpu.trial_shape(name)).to(args.device).eval()
        predictions, ties, adjusted = predict(model, work, args.device)
        result = {
            "sha256": sha,
            "recipe": name,
            "exam_sha256": digest,
            "seed": args.seed,
            "torch": str(torch.__version__),
            "device": args.device,
            "predictions": predictions,
            "ties": ties,
        }
        if getattr(args, "assignment_margins", False):
            result["assignment_margins"] = assignment_margins(rows, adjusted)
        with (args.out / (name + ".json")).open("xb") as f:
            f.write(pack.canonical(result))
        print(name, len(predictions), "pairs recorded; ties:", ties, flush=True)
        del model


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("receipts", type=Path, nargs="+")
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    score(parser.parse_args())
