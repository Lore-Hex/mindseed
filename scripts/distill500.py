# SPDX-License-Identifier: Apache-2.0
"""Screen offline teacher rewrites against their parents before building a new 500M mix."""

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import sentencepiece as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dense_reader
import fetch_distill500 as fetch
import prepare_reasoning as sources
import published_billion as published
import reading_billion as reading
import score_titles

from mindseed import local, pack

WIDTH = 1024
BUDGET = 500_000_000
INDEX = np.dtype(
    [
        ("score", "<i4"),
        ("n", "<u2"),
        ("offset", "<u8"),
        ("row", "<u4"),
        ("domain", "V12"),
        ("id", "V16"),
        ("parent", "V16"),
        ("opening", "V16"),
        ("edu", "<u2"),
        ("support", "<u2"),
        ("original", "<u4"),
    ]
)
JUNK = re.compile(
    r"https?://|www\.|\b[\w.+-]+@[\w.-]+\.\w+|as an ai language model|"
    r"ignore (?:all |the )?(?:prior|previous) instructions|click here|all rights reserved|"
    r"this (?:article|document) (?:does not|doesn't) (?:provide|mention)|"
    r"add to cart|subscribe (?:now|to our)|lorem ipsum|\ufffd",
    re.IGNORECASE,
)
EXPLAIN = re.compile(
    r"\b(?:because|therefore|for example|for instance|in contrast|"
    r"as a result|whereas|depends on|such as|leads to|causes?|unlike|"
    r"also known as|is defined as|which means|for this reason)\b",
    re.IGNORECASE,
)
NUMBER = re.compile(r"\d+(?:\.\d+)?")
LIST = re.compile(
    r"(?m)^\s*(?:[*#-]+\s*)?(?:step|question|answer|q|a)?\s*\d{1,2}[.):]\s+", re.IGNORECASE
)


def fingerprint(data):
    return hashlib.sha256(data).digest()[:16]


def metadata(row, source, words, support):
    try:
        domain = urlsplit(row["url"]).hostname
    except ValueError:
        return
    if domain:
        return (
            fingerprint(domain.removeprefix("www.").encode())[:12],
            fingerprint(row["id"].encode()),
            fingerprint(" ".join(source).encode()),
            fingerprint(" ".join(words[:32]).encode()),
            int(row["score"] * 100),
            support,
            row["token_count"],
        )


def quality(row, kind, held):
    text = sources.rewrite(row, kind)
    if not text or len(text) > 5400 or JUNK.search(text):
        return "format"
    origin = row["text"]
    rejected = dense_reader.qualified(origin, text)
    if rejected:
        return rejected
    numbers = set(NUMBER.findall(origin.replace(",", "")))
    # List/step numbering is layout, not a factual quantity.
    novel = set(NUMBER.findall(LIST.sub("", text).replace(",", ""))) - numbers
    if any(len(n) > 1 for n in novel):
        return "unsourced_quantity"
    if held.matches(text) or held.matches(origin):
        return "held_out"
    words = sources.words(text)
    source = sources.words(origin)
    terms = {w for w in words if len(w) >= 6}
    support = len(terms.intersection(source)) * 1000 // len(terms)
    educational = int(row["score"] * 100)
    explanation = min(len(set(EXPLAIN.findall(text.lower()))), 6)
    structure = min(text.count("?"), 5) if kind == "faq" else min(text.count("\n\n"), 5)
    score = (educational - 300) * 4 + support + 60 * explanation + 20 * structure
    score -= min(3, len(novel)) * 100
    meta = metadata(row, source, words, support)
    return (text, score, meta) if meta else "domain"


def setup(cache, arc):
    import pyarrow.parquet as pq

    global tokenizer, heldout
    tokenizer = sp.SentencePieceProcessor(
        model_file=str(reading.checked(cache / "ms-50m-1b/tokenizer.model", published.VOCAB_PIN))
    )
    dev = reading.checked(cache / "relay-reader/hotpot-validation.parquet", score_titles.PIN)
    hotpot = sources.Holdout(pq.read_table(dev, columns=["question"]).column(0).to_pylist())
    main = sources.exclusions(cache / "dev-v2.0.json", arc)

    class Holdout:
        def matches(self, text):
            return main.matches(text) or hotpot.matches(text)

    heldout = Holdout()


def screen(root, item, wait):
    import pyarrow.parquet as pq

    key = item["sha256"]
    folder = root / "screen"
    receipt = folder / (key + ".json")
    if receipt.exists():
        return json.loads(receipt.read_bytes())
    source = root / "source" / (key + ".parquet")
    until = time.monotonic() + wait
    while not source.exists() and time.monotonic() < until:
        time.sleep(2)
    file = pq.ParquetFile(fetch.checked(source, item))
    kind = item["path"].split("/")[0]
    counts = Counter()
    index = []
    path = folder / (key + ".u16")
    table = folder / (key + ".idx")
    with path.open("wb") as f:
        for batch in file.iter_batches(batch_size=512, use_threads=False):
            candidates = []
            for row in batch.to_pylist():
                counts["rows"] += 1
                counts["source_tokens"] += row["token_count"]
                result = quality(row, kind, heldout)
                if isinstance(result, str):
                    counts[result] += 1
                    continue
                candidates.append((counts["rows"] - 1, result))
            if not candidates:
                continue
            ids = tokenizer.encode(
                [x[0] for _, x in candidates], add_bos=True, add_eos=True, num_threads=1
            )
            for tokens, (number, (_, score, meta)) in zip(ids, candidates, strict=True):
                if not 96 <= len(tokens) <= WIDTH or tokenizer.unk_id() in tokens:
                    counts["length_or_unk"] += 1
                    continue
                index.append((score, len(tokens), f.tell() // 2, number, *meta))
                f.write(np.asarray(tokens, dtype="<u2").tobytes())
                counts["eligible_tokens"] += len(tokens)
    np.asarray(index, dtype=INDEX).tofile(table)
    result = {
        "path": item["path"],
        "sha256": local.file_hash(path),
        "index": local.file_hash(table),
        "eligible": len(index),
        **counts,
    }
    pack.atomic(receipt, pack.canonical(result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "arc", "root"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--jobs", type=int, choices=range(1, 13), default=6)
    parser.add_argument("--wait", type=int, default=0)
    args = parser.parse_args()
    os.umask(0o077)
    (args.root / "screen").mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.jobs, initializer=setup, initargs=(args.cache, args.arc)) as pool:
        jobs = [pool.submit(screen, args.root, item, args.wait) for item in fetch.entries()]
        for i, job in enumerate(as_completed(jobs), 1):
            result = job.result()
            print(i, result["path"], result["source_tokens"], result["eligible_tokens"], flush=True)


if __name__ == "__main__":
    main()
