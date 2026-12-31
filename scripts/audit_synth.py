# SPDX-License-Identifier: Apache-2.0
"""Audit a pinned SYNTH shard offline. Do not copy seed documents or publish weights."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import sentencepiece as sp

sys.path[:0] = [
    str(Path(__file__).resolve().parent),
    str(Path(__file__).resolve().parents[1] / "src"),
]
import prepare_reasoning as source

from mindseed import local

REV = "694ba86cbbf0b512e4e440266854bd723307e29f"
PIN = "5c2d9bd1607e151a0ef106399f1965451f296925713847dae97c4cdbf0a6503b"
COLUMNS = [
    "synth_id",
    "language",
    "exercise",
    "query",
    "query_seed_text",
    "query_seed_url",
    "seed_license",
    "synthetic_answer",
]


def text_pair(row):
    return (
        "[Source] "
        + row["query_seed_text"].strip()
        + "\nQuestion: "
        + row["query"].strip()
        + "\nAnswer:",
        row["synthetic_answer"].strip(),
    )


def candidates(shard, tok, holdout, stats):
    """Yield source metadata and complete prompt/answer pairs, never drafts."""
    if shard.is_symlink() or local.file_hash(shard) != PIN:
        raise ValueError("expected SYNTH/synth_001.parquet at " + REV)
    seen = set()
    for batch in pq.ParquetFile(shard).iter_batches(batch_size=512, columns=COLUMNS):
        samples = []
        for row in batch.to_pylist():
            stats["examined"] += 1
            if row["language"] != "en":
                stats["other_languages"] += 1
                continue
            if not all(isinstance(row[k], str) and row[k].strip() for k in COLUMNS):
                stats["incomplete"] += 1
                continue
            prompt, answer = text_pair(row)
            identity = hashlib.sha256(
                (" ".join(source.words(row["query"])) + "\n" + row["query_seed_url"]).encode()
            ).digest()
            if identity in seen:
                stats["repeat"] += 1
                continue
            if holdout.matches(prompt) or holdout.matches(answer):
                stats["overlap"] += 1
                continue
            samples.append((row, prompt, answer, identity))
            seen.add(identity)
        if not samples:
            continue
        prompts = tok.encode([s[1] for s in samples], add_bos=True, num_threads=4)
        answers = tok.encode([s[2] for s in samples], add_eos=True, num_threads=4)
        for (row, q, a, _), head, tail in zip(samples, prompts, answers, strict=True):
            n = len(head) + len(tail)
            if n > 1024:
                stats["too_long"] += 1
                continue
            if tok.unk_id() in tail or len(tail) < 2:
                stats["unrepresentable"] += 1
                continue
            stats["accepted"] += 1
            stats["tokens"] += n
            yield (
                {k: row[k] for k in ("synth_id", "exercise", "query_seed_url", "seed_license")},
                (q, a),
                n,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("shard", "tokenizer", "dev", "arc"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    stats, by_task, licenses = Counter(), Counter(), Counter()
    signature = hashlib.sha256()
    tok = sp.SentencePieceProcessor(model_file=str(args.tokenizer))
    holdout = source.exclusions(args.dev, args.arc)
    for meta, _, n in candidates(args.shard, tok, holdout, stats):
        by_task[meta["exercise"]] += n
        licenses[meta["seed_license"]] += 1
        signature.update((meta["synth_id"] + "\n").encode())
    print(
        json.dumps(
            {
                "revision": REV,
                "sha256": PIN,
                "tokenizer": local.file_hash(args.tokenizer),
                "counts": stats,
                "accepted_ids_sha256": signature.hexdigest(),
                "tokens_by_task": by_task,
                "seed_licenses": licenses,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
