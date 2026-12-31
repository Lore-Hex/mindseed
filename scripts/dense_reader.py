# SPDX-License-Identifier: Apache-2.0
"""Build a 1/7-budget public reader candidate. No GPU, network or model required."""

import argparse
import hashlib
import itertools
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import sentencepiece as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_reasoning as sources
import published_billion as published
import reading_billion as reading

from mindseed import local, pack

BUDGET = 10**9 // 7
READER = ("squad", "ropes", "hotpot", "drop")
END = re.compile(r"""[.!?][\s"')\]*]+$|[.!?]$""")


def qualified(origin, lesson):
    """Conservative evidence proxies, not a fact checker."""
    if not END.search(lesson):
        return "ending"
    nums = set(re.findall(r"\d+(?:\.\d+)?", origin.replace(",", "")))
    for match in reading.NUMBER.findall(lesson):
        if match.replace(",", "").strip("$.%, ") not in nums:
            return "new_number"
    terms = {w for w in sources.words(lesson) if len(w) >= 6}
    common = terms.intersection(sources.words(origin))
    if len(common) < 5 or len(common) * 5 < len(terms) * 2:
        return "weak_overlap"
    words = sources.words(lesson)
    grams = list(zip(words, words[1:], words[2:], words[3:]))
    if len(set(grams)) < 0.9 * len(grams):
        return "repetitive"
    return None


def lessons(args, kind, held, seen, counts):
    streams = (sources.rows(args.original, kind), sources.rows(args.extra, kind, extra=True))
    for pair in itertools.zip_longest(*streams):
        for row in pair:
            if row is None:
                continue
            counts["examined"] += 1
            text = sources.rewrite(row, kind)
            if not text:
                counts["format"] += 1
                continue
            reason = qualified(row["text"], text)
            if reason:
                counts[reason] += 1
                continue
            if held.matches(row["text"]) or held.matches(text):
                counts["eval_overlap"] += 1
                continue
            keys = [
                row["id"],
                hashlib.sha256(" ".join(sources.words(text)[:32]).encode()).digest(),
                hashlib.sha256(" ".join(sources.words(row["text"])).encode()).digest(),
            ]
            if any(k in seen for k in keys):
                counts["duplicate"] += 1
                continue
            seen.update(keys)
            yield text, ""


def reader_docs(path, meta):
    raw = np.memmap(reading.checked(path, meta["sha256"]), mode="r", dtype="<u2")
    ids = raw[raw != 65535]
    if len(ids) != meta["tokens"] or (ids >= reading.MARK).sum() != meta["weighted"]:
        raise ValueError("reader stream changed")
    docs = np.split(ids, np.flatnonzero(ids == 1)[1:])
    if len(docs) != meta["records"] or any(
        not 2 <= len(d) <= reading.WIDTH or d[0] != 1 or d[-1] != reading.MARK + 2 for d in docs
    ):
        raise ValueError("incomplete question")
    return docs


def build(args):
    meta = json.loads((published.META / "wsp100/reading.json").read_bytes())
    tok = sp.SentencePieceProcessor(
        model_file=str(reading.checked(args.mixed / "tokenizer.model", published.VOCAB_PIN))
    )
    held = sources.exclusions(args.dev, args.arc)
    report, docs, seen = {}, [], set()
    for kind in READER:
        records = reader_docs(args.mixed / (kind + ".u16"), meta[kind])
        docs.extend(records)
        report[kind] = {k: meta[kind][k] for k in ("tokens", "records", "weighted", "sha256")}
    remaining = BUDGET - sum(map(len, docs))
    for kind, quota in (("faq", remaining // 2), ("tutorial", remaining - remaining // 2)):
        counts = Counter()
        examples = lessons(args, kind, held, seen, counts)
        rows = sources.encoded(tok, examples, kind, counts)
        selected = sources.select(rows, quota, counts, passes=1)
        docs.extend(selected)
        report[kind] = dict(counts)
        print(kind, counts, flush=True)

    random.Random(1729).shuffle(docs)
    if sum(map(len, docs)) != BUDGET:
        raise ValueError("wrong token count")
    args.out.mkdir(mode=0o700, exist_ok=False)
    path = args.out / "records.u16"
    # Length prefixes are framing only, never training targets.
    with path.open("xb") as stream:
        for ids in docs:
            stream.write(len(ids).to_bytes(2, "little"))
            stream.write(ids.tobytes())
    manifest = {
        "format": "mindseed/dense-reader-v1",
        "targets": BUDGET,
        "records": len(docs),
        "sha256": local.file_hash(path),
        "tokenizer": published.VOCAB_PIN,
        "sources": report,
    }
    pack.atomic(args.out / "manifest.json", pack.canonical(manifest))
    print(path.name, manifest["sha256"])


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("mixed", "original", "extra", "dev", "arc", "out"):
        parser.add_argument(field, type=Path)
    build(parser.parse_args())
