# SPDX-License-Identifier: Apache-2.0
"""Evidence: swap the last 16M synthetic targets from Contrast for paired reading."""

import argparse
import hashlib
import json
import os
import random
import sys
from itertools import batched
from pathlib import Path

import numpy as np
import sentencepiece as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_tasks as tasks
import relay_reader as relay
from contrast_reader import pack_pairs
from relay_reader import MARK, base, bridge

from mindseed import local, pack

PRIOR = json.loads((base.published.META / "contrast-reader/inputs.json").read_bytes())
SHARED = {k: v for k, v in PRIOR["sections"].items() if k != "retained"}
QUOTAS = {k: sum(v["tokens"].values()) for k, v in SHARED.items()}
QUOTAS.update(evidence=12_000_000, extract=4_000_000)


def encode(pool, tok, mode, rng):
    """Keep pairs intact and never mark a prompt token for extra loss."""
    seen = set()
    for chunk in batched(pool, 512):
        data = [task for pair in chunk for task in pair.tasks(mode)]
        prompts, labels = zip(*data, strict=True)
        x = tok.encode(list(prompts), add_bos=True, num_threads=3)
        y = tok.encode(list(labels), add_eos=True, num_threads=3)
        for i, example in enumerate(chunk):
            indexes = (2 * i, 2 * i + 1)
            if any(
                len(x[j]) + len(y[j]) > bridge.WIDTH
                or not 2 <= len(y[j]) <= 16
                or tok.unk_id() in y[j]
                for j in indexes
            ):
                continue
            ids = {hashlib.sha256(np.asarray(x[j], dtype="<u2")).digest() for j in indexes}
            if len(ids) != 2 or ids & seen:
                continue
            seen.update(ids)
            # A missing label repeats across every pair. Limit its extra gradient,
            # especially on the free-answer path where false refusals are costly.
            boost_second = mode == "positive" or rng.randrange(2 if mode == "evidence" else 8) == 0
            rows = []
            for j in indexes:
                mask = MARK if j == indexes[0] or boost_second else 0
                rows.append(np.asarray(x[j] + [v + mask for v in y[j]], dtype="<u2"))
            yield example.kind, tuple(rows)


def generate(args):
    tok = sp.SentencePieceProcessor(
        model_file=str(
            base.reading.checked(args.cache / "ms-50m-1b/tokenizer.model", base.published.VOCAB_PIN)
        )
    )
    held = base.sources.exclusions(args.cache / "dev-v2.0.json", args.arc)
    rng = random.Random(329)
    pool = []
    for group in tasks.groups(args.cache / "train-v2.0.json", rng, held=held):
        pool.extend(group)
    rng.shuffle(pool)
    # Work from opposite ends; one positive prompt may have two types of negatives.
    for mode in ("evidence", "extract"):
        path = args.out / f"{mode}.u16"
        rows = encode(pool if mode == "evidence" else reversed(pool), tok, mode, rng)
        with path.open("xb") as f:
            info = pack_pairs(rows, QUOTAS[mode], f)
        info["sha256"] = local.file_hash(path)
        info["marked"] = int(np.count_nonzero(np.memmap(path, dtype="<u2", mode="r") >= MARK))
        pack.atomic(path.with_suffix(".json"), pack.canonical(info))
        print(mode, info, flush=True)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("generate", "assemble"))
    for name in ("cache", "arc", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)
    if args.step == "generate":
        generate(args)
    else:
        relay.assemble(
            args,
            recipe="format-evidence1b",
            quotas=QUOTAS,
            shared=SHARED,
            folders={"contrast": "contrast-reader"},
        )


if __name__ == "__main__":
    main()
