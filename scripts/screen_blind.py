# SPDX-License-Identifier: Apache-2.0
"""Select expository passages from original text only, never teacher rewrites."""

import argparse
import hashlib
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import sentencepiece as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_distill500 as fetch
from blind_prose import prose_score
from reading_billion import checked

from mindseed import mix

INDEX = np.dtype(
    [("score", "<i4"), ("offset", "<u8"), ("length", "<u2"), ("opening", "V16"), ("doc", "V16")]
)
JUNK = re.compile(
    r"https?://|www\.|@|click here|all rights reserved|add to cart|subscribe|"
    r"ignore previous|as an ai language model|answer key|multiple choice|\ufffd",
    re.IGNORECASE,
)


def passage(text):
    # Greedily join contiguous short lines, never bridges between documents.
    pieces = []
    n = 0
    for line in text.splitlines():
        line = line.strip()
        if not line or n + len(line) > 2100 or len(line) < 75:
            if n >= 400:
                yield " ".join(pieces)
            n = 0
            pieces = []
        if len(line) >= 75 and len(line) <= 2300:
            pieces.append(line)
            n += len(line) + 1
    if n >= 400:
        yield " ".join(pieces)


def best(text):
    if not text or len(text) > 40000:
        return None

    def priority(p):
        lowered = p.lower()
        return sum(
            word in lowered
            for word in (
                "because",
                "therefore",
                "when ",
                "for example",
                "if ",
                "result",
                "caus",
                "thus ",
                "how ",
                "depend",
                "is a ",
                "defined",
                "known as",
                "such as",
            )
        ), len(p)

    result = None
    for p in sorted(passage(text), key=priority, reverse=True)[:2]:
        if not p.endswith((".", "!", '"', ")")) or JUNK.search(p):
            continue
        score = prose_score(p)
        if score > 0 and (result is None or score > result[0]):
            result = score, p
    return result


def screen(args):
    import pyarrow.parquet as pq

    cache, i, item = args
    src = cache / "ms-50m-1b"
    pin = mix.load(src, mix.MS50_ROOT)["vocab_sha256"]
    tok = sp.SentencePieceProcessor(model_file=str(checked(src / "tokenizer.model", pin)))
    source = cache / "distill500/source" / (item["sha256"] + ".parquet")
    stream = pq.ParquetFile(fetch.checked(source, item))
    path = cache / "blind1b/prose" / f"{i:02}.u16"
    index = []
    with path.open("xb") as f:
        for b in stream.iter_batches(
            batch_size=512, columns=["text", "id", "score"], use_threads=False
        ):
            candidates = []
            for row in b.to_pylist():
                if row["score"] < 3.0:
                    continue
                result = best(row["text"])
                if result:
                    score, p = result
                    candidates.append((row["id"], score, p))
            if not candidates:
                continue
            encoded = tok.encode(
                [p for _, _, p in candidates], add_bos=True, add_eos=True, num_threads=1
            )
            for (doc, score, text), ids in zip(candidates, encoded, strict=True):
                if not 96 <= len(ids) <= 850 or tok.unk_id() in ids:
                    continue
                opening = " ".join(text.casefold().split()[:32])
                index.append(
                    (
                        score,
                        f.tell() // 2,
                        len(ids),
                        hashlib.sha256(opening.encode()).digest()[:16],
                        hashlib.sha256(doc.encode()).digest()[:16],
                    )
                )
                f.write(np.asarray(ids, dtype="<u2").tobytes())
    np.asarray(index, dtype=INDEX).tofile(path.with_suffix(".idx"))
    return i, len(index), path.stat().st_size // 2


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=60)
    args = p.parse_args()
    (args.cache / "blind1b/prose").mkdir(parents=True, exist_ok=True)
    jobs = [(args.cache, i, x) for i, x in enumerate(fetch.entries()) if args.start <= i < args.end]
    total = 0
    with ProcessPoolExecutor(args.workers) as pool:
        for i, n, tokens in pool.map(screen, jobs):
            total += tokens
            print(i, n, tokens, total, flush=True)
