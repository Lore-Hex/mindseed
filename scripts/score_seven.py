# SPDX-License-Identifier: Apache-2.0
"""Frozen MS-100M comparison to Brown et al., Table H.1 zero-shot accuracies."""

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
import reasoning_probes as reasoning
import score_science as science
from fetch_distill500 import checked, fetch

from mindseed import local, pack

# HF dataset, immutable revision, path, byte count, SHA-256, split size.
FILES = {
    "arc-easy": [
        "allenai/ai2_arc",
        "210d026faf9955653af8916fad021475a3f00453",
        "ARC-Easy/test-00000-of-00001.parquet",
        346257,
        "4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177",
        2376,
    ],
    "race-m": [
        "ehovy/race",
        "2fec9fd81f1dc971569a9b729c43f2f0e6436637",
        "middle/test-00000-of-00001.parquet",
        404725,
        "4ea3fb86ab6bbf8746dd0eb0ac1961a1fdbd1214d6d5a901c37b0cad5b5c5971",
        1436,
    ],
    "race-h": [
        "ehovy/race",
        "2fec9fd81f1dc971569a9b729c43f2f0e6436637",
        "high/test-00000-of-00001.parquet",
        1683666,
        "97ef697f4c81e804eb43e7a667a6ac7bb06c11a99cfa537997ae5e2f6c5db2b7",
        3498,
    ],
    "hellaswag": [
        "Rowan/hellaswag",
        "218ec52e09a7e7462a5400043bb9a69a41d06b76",
        "data/validation-00000-of-00001.parquet",
        6315951,
        "899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd",
        10042,
    ],
    "lambada": [
        "EleutherAI/lambada_openai",
        "900124bf3b8235c6daf21033af9948b3f07346c4",
        "default/test/default.parquet",
        1157764,
        "99d8a9e54cda761c6340ddd4fa6feda7f846ffb0e716afa52968dea75495eea7",
        5153,
    ],
    "piqa": [
        "ybisk/piqa",
        "142c51238b3ca2bc61e9a075913871b8b600e8e1",
        "plain_text/validation/0000.parquet",
        301200,
        "40e1677bba609c8801deacc171d76f3e24c083f365c95a1cbda7520c923dfea2",
        1838,
    ],
}
TASKS = ("arc-easy", "openbookqa", "piqa", "lambada", "hellaswag", "race-m", "race-h")
PRIOR = {"arc-easy": "Answer:", "openbookqa": "Answer:", "race-m": "A:", "race-h": "A:"}
PRIOR.update(dict.fromkeys(reasoning.TASKS, "Answer:"))


def dataset(folder, task, *, download=False):
    import pyarrow.parquet as pq

    if task in reasoning.TASKS:
        return reasoning.rows(folder, task, download=download)
    if task == "openbookqa":
        return science.read_split(folder, task, download=download)
    repo, revision, filename, size, sha, total = FILES[task]
    meta = {"path": filename, "bytes": size, "sha256": sha}
    old_arc = folder.parent / "arc-easy-4160597d.parquet"
    if task == "arc-easy" and old_arc.exists():
        path = checked(old_arc, meta)
    else:
        if download:
            fetch(folder, meta, base=f"https://huggingface.co/datasets/{repo}/resolve/{revision}")
        path = checked(folder / (sha + ".parquet"), meta)
    rows = pq.read_table(path).to_pylist()
    if len(rows) != total:
        raise ValueError("incomplete evaluation file")
    return rows


def clean(text):
    # Same WikiHow markup cleanup as the EleutherAI HellaSwag task.
    text = text.strip().replace(" [title]", ". ")
    return re.sub(r"\[.*?\]", "", text).replace("  ", " ")


def example(task, row):
    if task in reasoning.TASKS:
        return reasoning.example(task, row)
    if task == "openbookqa":
        return science.item(row, task)
    if task == "arc-easy":
        choices = row["choices"]
        return (
            "Question: " + row["question"] + "\nAnswer:",
            choices["text"],
            choices["label"].index(row["answerKey"].strip()),
        )
    if task == "piqa":
        return row["goal"], [row["sol1"], row["sol2"]], int(row["label"])
    if task == "hellaswag":
        prefix = row["activity_label"] + ": " + row["ctx_a"] + " " + row["ctx_b"].capitalize()
        return clean(prefix), [clean(x) for x in row["endings"]], int(row["label"])
    if task == "lambada":
        stem, word = row["text"].rsplit(" ", 1)
        return stem, [word], 0
    if task in ("race-m", "race-h"):
        stem = "Article:\n" + row["article"] + "\nQ: " + row["question"] + "\nA:"
        return stem, row["options"], ["A", "B", "C", "D"].index(row["answer"])
    raise ValueError(task)


def tokens(tok, stem, choices):
    stem = stem.rstrip()
    prefix = tok.encode(stem, add_bos=True)
    completions = []
    for choice in choices:
        ids = tok.encode(stem + " " + choice, add_bos=True)
        if ids[: len(prefix)] != prefix or len(ids) <= len(prefix):
            raise ValueError("empty or ambiguous completion")
        completions.append(ids[len(prefix) :])
    return prefix, completions


def prepare(tok, task, rows, *, omit=None):
    encoded, priors, offsets, labels = [], [], [0], []
    truncated = 0
    if omit and (task not in ("race-m", "race-h") or omit not in ("article", "question")):
        raise ValueError("only RACE controls can omit the article or question")
    for row in rows:
        if omit:
            row = {**row, omit: ""}
        stem, choices, key = example(task, row)
        expected = {
            "piqa": 2,
            "lambada": 1,
            "folio": 3,
            "objects": 3,
            "lies": 2,
            "lies-flipped": 2,
            "navigate": 2,
        }.get(task, 4)
        if not (0 <= key < len(choices)) or (
            len(choices) not in ((3, 4, 5) if task == "arc-easy" else (expected,))
        ):
            raise ValueError("unexpected answer set")
        prefix, endings = tokens(tok, stem, choices)
        # Reserve the same context for every choice. Never drop a question
        # or favor shorter candidates on articles over the 1024-token limit.
        available = gpu.LENGTH + 1 - max(map(len, endings))
        if len(prefix) > available:
            if not task.startswith("race-") or available < 2:
                raise ValueError("overlength prompt")
            prefix = prefix[:1] + prefix[-(available - 1) :]
            truncated += 1
        encoded.extend((prefix + tail, len(prefix)) for tail in endings)
        if task in PRIOR:
            blank, check = tokens(tok, PRIOR[task], choices)
            if check != endings:
                raise ValueError("inconsistent prior tokenization")
            priors.extend((blank + tail, len(blank)) for tail in endings)
        offsets.append(len(encoded))
        labels.append(key)
    return encoded, priors, offsets, labels, truncated


def grade(task, work, values, prior=None):
    encoded, _, offsets, labels, truncated = work
    if not np.isfinite(values).all() or values.shape != (offsets[-1],):
        raise ValueError("bad scores")
    ties = 0
    if task == "lambada":
        hits = values.astype(bool)
    else:
        if task in PRIOR:
            if prior is None or prior.shape != values.shape or not np.isfinite(prior).all():
                raise ValueError("bad priors")
            scores = values - prior
        else:
            scores = values / np.array([len(ids) - n for ids, n in encoded])
        hits = []
        for i, key in enumerate(labels):
            choices = scores[offsets[i] : offsets[i + 1]]
            ties += int((choices == choices.max()).sum() > 1)
            hits.append(choices.argmax() == key)
    order = "".join("1" if x else "0" for x in hits)
    return {
        "n": len(order),
        "correct": order.count("1"),
        "order": order,
        "ties": ties,
        "truncated": truncated,
    }


def race_scores(model, encoded, device, block=64):
    """Share exact article prefixes, never a previous question's answer."""
    from collections import defaultdict

    import torch

    groups = defaultdict(lambda: defaultdict(list))
    for i, (ids, n) in enumerate(encoded):
        # Leave at least one prompt token to predict the first answer piece.
        cut = (n - 1) // block * block
        groups[cut][tuple(ids[:cut])].append(i)

    result = np.full(len(encoded), np.nan)
    with torch.inference_mode():
        for cut, prefixes in groups.items():
            pending = []
            for prefix, indices in prefixes.items():
                for start in range(0, len(indices), 32):
                    part = indices[start : start + 32]
                    if sum(len(p) for _, p in pending) + len(part) > 32:
                        score_branches(model, encoded, device, cut, pending, result)
                        pending = []
                    pending.append((prefix, part))
            if pending:
                score_branches(model, encoded, device, cut, pending, result)
    return result


def score_branches(model, encoded, device, cut, pending, result):
    import torch
    from score_wsp50 import cached_step

    indices = [i for _, part in pending for i in part]
    width = max(len(encoded[i][0]) - 1 - cut for i in indices)
    width = min((width + 15) // 16 * 16, len(model.cos) - cut)
    inputs = np.zeros((len(indices), width), dtype=np.int64)
    locations, targets, offsets = [], [], [0]
    for j, i in enumerate(indices):
        ids, n = encoded[i]
        inputs[j, : len(ids) - 1 - cut] = ids[cut:-1]
        locations.extend(range(j * width + n - 1 - cut, j * width + len(ids) - 1 - cut))
        targets.extend(ids[n:])
        offsets.append(len(targets))

    cache = []
    pad = torch.zeros(len(indices), device=device, dtype=torch.long)
    if cut:
        shared = torch.tensor([p for p, _ in pending], device=device)
        cached_step(model, shared, pad[: len(pending)], cache, 0)
        owners = torch.tensor(
            [j for j, (_, part) in enumerate(pending) for _ in part], device=device
        )
        cache = [(k.index_select(0, owners), v.index_select(0, owners)) for k, v in cache]
    logits = cached_step(
        model,
        torch.from_numpy(inputs).to(device),
        pad,
        cache,
        cut,
        positions=torch.tensor(locations, device=device),
    )
    ll = logits.float().log_softmax(-1).gather(1, torch.tensor(targets, device=device)[:, None])
    result[indices] = np.add.reduceat(ll.cpu().numpy().ravel().astype(np.float64), offsets[:-1])


def evaluate(args):
    import score_reading_billion as b
    import torch

    torch.set_num_threads(1)
    models = {}
    cache = local.cache_dir()
    pins = json.loads((ROOT / "data/science-transfer/results.json").read_bytes())["models"]
    tok = b.tokenizer(args.folder.parent / "ms-50m-1b/tokenizer.model")
    for receipt in args.receipts:
        info = json.loads(receipt.read_bytes())
        path, plan = local.checked_build(cache, local.resolve_id(cache, info["build_id"]))
        recipe = info["recipe"]
        sha = local.file_hash(path)
        if (
            plan["profile"] != "ms-100m"
            or plan["quant"] != "Q8_0"
            or plan["tokens"] != 10**9
            or info["targets"] != 10**9
            or plan["recipe"] != "public-ablation-v1:" + recipe
            or plan["root"] != gpu.public_root(recipe)
            or sha != info["sha256"]
        ):
            raise ValueError("wrong trial")
        if any(v["recipe"] == recipe and v["sha256"] != sha for v in pins.values()):
            raise ValueError("model differs from frozen science checkpoint")
        models[recipe] = (
            b.sc.load_q8(path, dims=gpu.trial_shape(recipe)).to(args.device).eval(),
            sha,
        )
    for task in args.tasks:
        rows = dataset(args.folder, task)
        work = prepare(tok, task, rows, omit=args.omit)
        if args.omit and (work[-1] or prepare(tok, task, rows)[-1]):
            raise ValueError("controls require an untruncated split")
        label = task if not args.omit else f"{task}-no-{args.omit}"
        print(task, len(rows), "items,", work[-1], "truncated", flush=True)
        for recipe, (model, sha) in models.items():

            def score(batch, *, greedy=False, model=model):
                return science.score_continuations(
                    model, batch, args.device, batch=24, greedy=greedy
                )

            if task.startswith("race-"):
                values = race_scores(model, work[0], args.device)
            else:
                values = score(work[0], greedy=task == "lambada")
            prior = score(work[1]) if work[1] else None
            stats = grade(task, work, values, prior)
            result = {
                "task": label,
                "recipe": recipe,
                "sha256": sha,
                "device": args.device,
                "torch": str(torch.__version__),
                **stats,
            }
            with (args.out / (recipe + "-" + label + ".json")).open("xb") as f:
                f.write(pack.canonical(result))
            print(recipe, label, stats["correct"], stats["n"], "ties", stats["ties"], flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    get = sub.add_parser("fetch")
    get.add_argument("folder", type=Path)
    get.add_argument("--reasoning", action="store_true")
    run = sub.add_parser("score")
    run.add_argument("folder", type=Path)
    run.add_argument("out", type=Path)
    run.add_argument("receipts", type=Path, nargs="+")
    run.add_argument("--device", choices=("mps", "cpu"), default="cpu")
    run.add_argument("--tasks", choices=(*TASKS, *reasoning.TASKS), nargs="+", default=TASKS)
    run.add_argument("--omit", choices=("article", "question"))
    args = parser.parse_args()
    if args.action == "fetch":
        args.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        for task in reasoning.TASKS if args.reasoning else TASKS:
            print(task, len(dataset(args.folder, task, download=True)))
    else:
        args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
        evaluate(args)
