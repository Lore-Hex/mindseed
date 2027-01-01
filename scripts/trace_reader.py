# SPDX-License-Identifier: Apache-2.0
"""Trace: replace 16M Evidence targets with linked reading and selector-only refusals."""

import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np
import sentencepiece as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_reader as evidence
import evidence_tasks as tasks
import score_titles
import trace_tasks
from contrast_reader import pack_pairs
from relay_reader import MARK, assemble, base

from mindseed import local, pack

RECIPE = "format-trace1b"
ADDED = {
    "human": 3_000_000,
    "chain": 4_000_000,
    "follow": 4_000_000,
    "sibling": 3_000_000,
    "swapped": 2_000_000,
}
QUOTAS = {k: evidence.QUOTAS[k] for k in evidence.SHARED} | ADDED


def chains(cache, original, held):
    import pyarrow.parquet as pq

    path = base.reading.checked(cache / "relay-reader/hotpot-validation.parquet", score_titles.PIN)
    questions = pq.read_table(path, columns=["question"]).column(0).to_pylist()
    seen = {tuple(base.sources.words(q)) for q in questions}
    pool = []
    for row in base.sources.rows(original, "hotpot"):
        chain = trace_tasks.chain(row)
        if chain is None:
            continue
        key = tuple(base.sources.words(chain.question))
        if key in seen or any(
            held.matches(s) for s in (chain.question, chain.first, chain.last, *chain.distractors)
        ):
            continue
        seen.add(key)
        pool.append(chain)
    return pool


def views(pool, rng, *, verify):
    # Vary the distractors and position of each supporting fact between passes.
    for _ in range(4):
        for item in rng.sample(pool, len(pool)):
            if verify:
                yield item.view(rng, break_link=bool(rng.randrange(2)))
            else:
                yield item.follow(rng)


def generate(args):
    tok = sp.SentencePieceProcessor(
        model_file=str(
            base.reading.checked(args.cache / "ms-50m-1b/tokenizer.model", base.published.VOCAB_PIN)
        )
    )
    held = base.sources.exclusions(args.cache / "dev-v2.0.json", args.arc)
    pool = chains(args.cache, args.original, held)
    print("distinct training links", len(pool), flush=True)
    for i, (name, quota) in enumerate(ADDED.items()):
        rng = random.Random(5181 + i)
        mode = "positive" if name in ("swapped", "follow") else "evidence"
        if name == "human":
            groups = tasks.groups(args.cache / "train-v2.0.json", rng, held=held)
            lessons = [p for g in groups for p in g if p.kind == "human"]
            rng.shuffle(lessons)
        elif name in ("chain", "follow"):
            lessons = views(pool, rng, verify=name == "chain")
        else:
            lessons = (
                p
                for p in trace_tasks.manuals(rng, verify=name == "sibling")
                if not any(held.matches(x) for x, _ in p.tasks(mode))
            )
        path = args.out / f"{name}.u16"
        with path.open("xb") as f:
            info = pack_pairs(evidence.encode(lessons, tok, mode, rng), quota, f)
        info["sha256"] = local.file_hash(path)
        info["marked"] = int(np.count_nonzero(np.memmap(path, dtype="<u2", mode="r") >= MARK))
        pack.atomic(path.with_suffix(".json"), pack.canonical(info))
        print(name, info, flush=True)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("generate", "assemble"))
    for name in ("cache", "arc", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--original", type=Path, help="pinned HotpotQA training shards")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)
    if args.step == "generate":
        if not args.original:
            parser.error("generate requires --original")
        generate(args)
    else:
        assemble(
            args,
            recipe=RECIPE,
            quotas=QUOTAS,
            shared=evidence.SHARED,
            folders={"contrast": "contrast-reader"},
        )


if __name__ == "__main__":
    main()
