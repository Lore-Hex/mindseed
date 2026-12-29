# SPDX-License-Identifier: Apache-2.0
"""Tokenize new public shards once, withholding prior documents and benchmark passages."""

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import sentencepiece as spm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_reasoning import exclusions

from mindseed import local, mix

PREVIOUS = {
    "fineweb-edu-dedup.parquet": "220d0c36f13f24046f080dcd9a9339862d6a0e43f214dd430ed20552c265e309",
    "fineweb-edu-1.parquet": "042c3142b34e287b9e010f0caec83a0e5325a7332559de26229a4e83da9c3eea",
    "cosmopedia-v2.parquet": "5a25721146377d6e7f288c244e991df93e672b8cc3e535fd4aac5da4cdb1491d",
}
# HuggingFaceTB/smollm-corpus, same immutable revision as data/sources.json.
SHARDS = {
    "fineweb-edu-dedup/train-00002-of-00234.parquet": "6852af18f8f2441e68b37fe70794ceaebab6cf83ba3e9e842e7eec7fd34aafd9",
    "cosmopedia-v2/train-00001-of-00104.parquet": "6d7662f05a7652ce0075e5986bd69161943baf640c15b6ef720cfaef11c4ae60",
    "fineweb-edu-dedup/train-00003-of-00234.parquet": "cfb9a70502a8fa59598f4ca5f327d2cf535234d8e007c16ae35ff2c87daea9d9",
    "cosmopedia-v2/train-00002-of-00104.parquet": "2c3ec2f6507548a1cea06b5d9da049ba885ff2610a39c5e63b9d3eda091eb5de",
}
BUDGET = {"fineweb-edu-dedup": 1_370_000_000, "cosmopedia-v2": 600_000_000}
RESERVE_SOURCE = "cosmopedia-v2/train-00002-of-00104.parquet"
RESERVE_START = 360_448  # batch boundary after the last consumed document


def digest(text):
    return hashlib.sha256(text.strip().encode("utf-8")).digest()


def batches(path, pin, wait):
    deadline = time.monotonic() + wait
    while True:
        if path.is_file() and local.file_hash(path) == pin:
            break
        if time.monotonic() >= deadline:
            raise ValueError(f"missing or unverified input {path.name}")
        time.sleep(15)
    for batch in pq.ParquetFile(path).iter_batches(batch_size=1024, columns=["text"]):
        yield batch.column(0).to_pylist()


def build(args):
    baseline = mix.load(args.base, mix.MS50_ROOT)
    if local.file_hash(args.base / "tokenizer.model") != baseline["vocab_sha256"]:
        raise ValueError("tokenizer mismatch")
    tok = spm.SentencePieceProcessor(model_file=str(args.base / "tokenizer.model"))
    exclude = exclusions(args.dev, args.arc)
    args.output.mkdir(exist_ok=False)
    seen = set()
    for name, pin in PREVIOUS.items():
        for batch in batches(args.previous / name, pin, 0):
            seen.update(digest(t) for t in batch if t)
        print("previous", name, len(seen), flush=True)
    counts = Counter()
    audit = {"previous_documents": len(seen), "sources": {}}
    for name, pin in SHARDS.items():
        kind, file = name.split("/")
        if counts[kind] >= BUDGET[kind]:
            continue
        stats = Counter()
        before = counts[kind]
        with (args.output / (kind + ".u16")).open("ab") as out:
            for batch in batches(args.raw / file, pin, args.wait):
                unique = []
                for text in batch:
                    text = (text or "").strip()
                    if len(text) < 200 or len(text) > 500000 or "\0" in text:
                        stats["quality"] += 1
                        continue
                    key = digest(text)
                    if key[0] < 4 or key in seen:
                        stats["prior_duplicate_or_reserved"] += 1
                        continue
                    seen.add(key)
                    if exclude.matches(text):
                        stats["holdout"] += 1
                        continue
                    unique.append(text)
                if not unique:
                    continue
                rows = tok.encode(
                    unique,
                    add_bos=True,
                    add_eos=True,
                    num_threads=args.threads,
                    return_type="numpy",
                )
                ids = np.concatenate(rows)[: BUDGET[kind] - counts[kind]].astype("<u2")
                out.write(ids)
                stats["documents"] += int(np.count_nonzero(ids == tok.bos_id()))
                counts[kind] += len(ids)
                if counts[kind] // 100_000_000 != (counts[kind] - len(ids)) // 100_000_000:
                    print(kind, counts[kind], flush=True)
                if counts[kind] == BUDGET[kind]:
                    break
        audit["sources"][name] = {**stats, "targets": counts[kind] - before, "sha256": pin}
        print(name, audit["sources"][name], flush=True)
    if counts != BUDGET:
        raise ValueError(f"insufficient unique tokens; not repeating: {counts}")
    audit["tokens"] = {kind: local.file_hash(args.output / (kind + ".u16")) for kind in counts}
    (args.output / "text.json").write_text(json.dumps(audit, indent=2) + "\n")


def reserve(args):
    """Keep an unconsumed tail for replacing degenerate Cosmopedia windows."""
    audit = json.loads((args.output / "text.json").read_bytes())
    counts = audit["sources"][RESERVE_SOURCE]
    upper = sum(
        counts[k] for k in ("prior_duplicate_or_reserved", "quality", "documents", "holdout")
    )
    if upper + 1024 >= RESERVE_START:
        raise ValueError("reserve overlaps source prefix")
    tok = spm.SentencePieceProcessor(model_file=str(args.base / "tokenizer.model"))
    if (
        local.file_hash(args.base / "tokenizer.model")
        != mix.load(args.base, mix.MS50_ROOT)["vocab_sha256"]
    ):
        raise ValueError("tokenizer mismatch")
    exclude = exclusions(args.dev, args.arc)
    seen = set()
    sources = [(args.previous / name, pin) for name, pin in PREVIOUS.items()]
    sources.extend((args.raw / Path(name).name, pin) for name, pin in SHARDS.items())
    for path, pin in sources:
        for i, batch in enumerate(batches(path, pin, 0)):
            if pin == SHARDS[RESERVE_SOURCE] and i * 1024 >= RESERVE_START:
                break
            seen.update(digest(t) for t in batch if t)
    rows = []
    size = 0
    for i, batch in enumerate(
        batches(args.raw / Path(RESERVE_SOURCE).name, SHARDS[RESERVE_SOURCE], 0)
    ):
        if i * 1024 < RESERVE_START:
            continue
        for text in batch:
            text = (text or "").strip()
            if not 200 <= len(text) <= 500_000 or "\0" in text:
                continue
            key = digest(text)
            if key[0] < 4 or key in seen or exclude.matches(text):
                continue
            seen.add(key)
            ids = tok.encode(text, add_bos=True, add_eos=True, return_type="numpy")
            rows.append(ids)
            size += len(ids)
            if size >= 1_048_576:
                with (args.output / "reserve.u16").open("xb") as out:
                    out.write(np.concatenate(rows)[:1_048_576].astype("<u2"))
                print("reserve", local.file_hash(args.output / "reserve.u16"), flush=True)
                return
    raise ValueError("exhausted fresh text")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("previous", "raw", "base", "dev", "arc", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--wait", type=int, default=0)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--reserve-only", action="store_true")
    args = parser.parse_args()
    if not args.reserve_only:
        build(args)
    reserve(args)
