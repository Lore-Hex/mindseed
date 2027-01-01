# SPDX-License-Identifier: Apache-2.0
"""Full zero-shot SciQ and OpenBookQA tests on a verified local MS-100M Q8."""

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import bench_8gpu as gpu
from fetch_distill500 import checked, fetch

from mindseed import local, pack

SPLITS = {
    "sciq": {
        "revision": "2c94ad3e1aafab77146f384e23536f97a4849815",
        "path": "data/test-00000-of-00001.parquet",
        "bytes": 342808,
        "sha256": "3a719356a29b127fc54ef3c7f51a034db4bd105d5717215e8c85d2aa58d60667",
        "n": 1000,
    },
    "openbookqa": {
        "revision": "388097ea7776314e93a529163e0fea805b8a6454",
        "path": "main/test-00000-of-00001.parquet",
        "bytes": 55535,
        "sha256": "cd5483e366daa230c1c87bbdc512d8b7229f14f6dd04d19fc8b1a3855aaaa8a3",
        "n": 500,
    },
}


def read_split(folder, name, *, download=False):
    import pyarrow.parquet as pq

    meta = SPLITS[name]
    if download:
        folder.mkdir(mode=0o700, exist_ok=True)
        base = f"https://huggingface.co/datasets/allenai/{name}/resolve/{meta['revision']}"
        fetch(folder, meta, base=base)
    path = checked(folder / (meta["sha256"] + ".parquet"), meta)
    rows = pq.read_table(path).to_pylist()
    if len(rows) != meta["n"]:
        raise ValueError("incomplete test split")
    return rows


def item(row, task):
    # EleutherAI task templates. Score each continuation separately: no
    # option letters, other choices or answer key enter the model context.
    if task == "openbookqa":
        return (
            row["question_stem"],
            row["choices"]["text"],
            row["choices"]["label"].index(row["answerKey"].lstrip()),
        )
    if task not in ("sciq", "sciq_no_passage", "sciq_no_question"):
        raise ValueError("unknown task")
    passage = "" if task == "sciq_no_passage" else row["support"].lstrip()
    question = "" if task == "sciq_no_question" else row["question"]
    stem = f"{passage}\nQuestion: {question}\nAnswer:"
    choices = [row[f"distractor{i}"] for i in range(1, 4)] + [row["correct_answer"]]
    return stem, choices, 3


def encode(tok, examples):
    rows = []
    for stem, choices, _ in examples:
        prefix = tok.encode(stem.rstrip(), add_bos=True)
        if len(choices) != 4:
            raise ValueError("expected four choices")
        for choice in choices:
            ids = tok.encode(stem.rstrip() + " " + choice, add_bos=True)
            n = len(prefix)
            if ids[:n] != prefix or not n < len(ids) <= gpu.LENGTH + 1:
                raise ValueError("ambiguous boundary or overlength input")
            rows.append((ids, n))
    return rows


def likelihoods(model, rows, device, *, batch=16):
    return score_continuations(model, rows, device, batch=batch).reshape(-1, 4)


def score_continuations(model, rows, device, *, batch=16, greedy=False):
    import torch

    # Right padding never precedes a target. Only sum log probabilities
    # of the option tokens; the prompt, EOS and padding have zero weight.
    scores = np.empty(len(rows), dtype=np.float64)
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]))
    with torch.inference_mode():
        for start in range(0, len(order), batch):
            pick = order[start : start + batch]
            width = ((len(rows[pick[-1]][0]) - 2) // 32 + 1) * 32
            inputs = np.zeros((len(pick), width), dtype=np.int64)
            locations, targets, offsets = [], [], [0]
            for j, i in enumerate(pick):
                ids, n = rows[i]
                inputs[j, : len(ids) - 1] = ids[:-1]
                locations.extend(range(j * width + n - 1, j * width + len(ids) - 1))
                targets.extend(ids[n:])
                offsets.append(len(targets))
            logits = model(torch.from_numpy(inputs).to(device))
            chosen = logits.flatten(0, 1).index_select(0, torch.tensor(locations, device=device))
            expected = torch.tensor(targets, device=device)
            if greedy:
                # Teacher forcing is exact for whole-word top-1: after the
                # first mismatch, no later prediction can rescue the item.
                if not torch.isfinite(chosen).all().item():
                    raise ValueError("non-finite continuation logits")
                matches = chosen.argmax(-1) == expected
                scores[pick] = np.logical_and.reduceat(matches.cpu().numpy(), offsets[:-1])
            else:
                token_ll = chosen.float().log_softmax(-1).gather(1, expected[:, None])
                scores[pick] = np.add.reduceat(
                    token_ll.cpu().numpy().ravel().astype(np.float64), offsets[:-1]
                )
    if not np.isfinite(scores).all():
        raise ValueError("non-finite option likelihood")
    return scores


def summarize(examples, scores):
    target = np.array([r[2] for r in examples])
    lengths = np.array([[len(c) for c in r[1]] for r in examples])
    if scores.shape != lengths.shape or not lengths.all():
        raise ValueError("incomplete options")
    out = {}
    for name, ll in (("acc", scores), ("acc_norm", scores / lengths)):
        wins = ll.argmax(axis=1) == target
        out[name] = {
            "correct": int(wins.sum()),
            "n": len(wins),
            "ties": int(((ll == ll.max(axis=1, keepdims=True)).sum(axis=1) > 1).sum()),
            "order": "".join("1" if w else "0" for w in wins),
        }
    return out


def literal(row):
    """A model-free control. Choose uniformly among mentioned options or all four."""

    def words(text):
        return " " + " ".join(re.findall(r"\w+", text.casefold())) + " "

    support = words(row["support"])
    _, choices, gold = item(row, "sciq")
    hits = [i for i, c in enumerate(choices) if words(c) in support]
    return hits, (float(gold in hits) / len(hits) if hits else 0.25)


def score(args, tasks=("sciq", "sciq_no_passage", "sciq_no_question", "openbookqa")):
    import score_reading_billion as b
    import torch

    torch.set_num_threads(1)
    receipt = json.loads(args.receipt.read_bytes())
    cache = local.cache_dir()
    path, plan = local.checked_build(cache, local.resolve_id(cache, receipt["build_id"]))
    recipe = receipt["recipe"]
    if (
        recipe not in gpu.SINGLE_RUNS
        or plan["recipe"] != "public-ablation-v1:" + recipe
        or plan["root"] != gpu.public_root(recipe)
        or plan["profile"] != "ms-100m"
        or plan["quant"] != "Q8_0"
        or plan["tokens"] != receipt["targets"]
        or plan["tokens"] != 10**9
        or local.file_hash(path) != receipt["sha256"]
    ):
        raise ValueError("expected a verified 1B MS-100M Q8 trial")
    tok = b.tokenizer(args.cache / "ms-50m-1b/tokenizer.model")
    model = b.sc.load_q8(path, dims=gpu.trial_shape(recipe)).to(args.device).eval()
    suite = {}
    for task in tasks:
        split = "openbookqa" if task == "openbookqa" else "sciq"
        data = read_split(args.folder, split)
        examples = [item(row, task) for row in data]
        scores = likelihoods(model, encode(tok, examples), args.device)
        result = summarize(examples, scores)
        suite[task] = result
        print(recipe, task, {k: v["correct"] for k, v in result.items()}, flush=True)
    return {
        "recipe": recipe,
        "sha256": receipt["sha256"],
        "tasks": suite,
        "device": args.device,
        "torch": str(torch.__version__),
    }


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    get = sub.add_parser("fetch")
    get.add_argument("folder", type=Path)
    run = sub.add_parser("score")
    for arg in ("folder", "cache", "receipt", "output"):
        run.add_argument(arg, type=Path)
    run.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    args = parser.parse_args()
    if args.action == "fetch":
        for name in SPLITS:
            print(name, len(read_split(args.folder, name, download=True)))
    else:
        result = score(args)
        with args.output.open("xb") as f:
            f.write(pack.canonical(result))
