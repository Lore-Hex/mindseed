# SPDX-License-Identifier: Apache-2.0
"""Screen complete encyclopedia paragraphs independently of model scores."""

import argparse
import json
import os
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import anchor_sources
import distill500 as distill
from balanced_reader import EXPLAIN, SCIENCE
from distill500 import local, pack, sources

WIKI = ("simple", "en0", "en1", "en2", "en4", "en9", "en13", "en20")
INDEX = np.dtype(
    [
        ("score", "<i4"),
        ("offset", "<u8"),
        ("n", "<u2"),
        ("row", "<u4"),
        ("line", "<u4"),
        ("prefix", "V16"),
    ]
)
SUBJECTS = set(SCIENCE) | {
    "biology",
    "chemistry",
    "physics",
    "geology",
    "astronomy",
    "mathematics",
    "engineering",
    "theory",
    "definition",
    "language",
    "history",
    "geography",
    "system",
    "research",
    "technology",
    "population",
    "property",
    "properties",
    "observed",
    "method",
    "measurement",
    "model",
    "known",
    "defined",
    "discovered",
    "equation",
    "function",
}
LINKS = set(EXPLAIN) | {"example", "since", "although", "unlike", "thus", "hence", "instead"}
WEAK = re.compile(r"^(?:This|They|It|These|Those|He|She|His|Her|Their|Such|Its|However)\b")
LISTS = re.compile(
    r"\b(?:may refer to|citation needed|disambiguation|redirects here)\b", re.IGNORECASE
)


def title_key(s):
    return " ".join(sources.words(s))


def score(text):
    if not (
        220 <= len(text) <= 2400
        and text[0].isupper()
        and text.endswith(".")
        and ". " in text
        and not any(c in text for c in "|{}[]<>")
    ):
        return 0
    words = sources.words(text)
    if not words or text.count(",") > len(words) / 7:
        return 0
    vocab = set(words)
    if len(vocab) < 25 or len(vocab) * 2 < len(words):
        return 0
    anchors = min(6, len(vocab & SUBJECTS))
    links = min(5, len(vocab & LINKS))
    signals = min(4, len(set(distill.EXPLAIN.findall(text.lower()))))
    if not (anchors or links or signals) or LISTS.search(text) or distill.JUNK.search(text):
        return 0
    return (
        24 * anchors
        + 31 * links
        + 52 * signals
        + min(30, len(words) // 3)
        - 24 * bool(WEAK.search(text))
        - 5 * sum(w.isnumeric() for w in words)
    )


def exclusions(cache):
    import pyarrow.parquet as pq

    dev = cache / "relay-reader/hotpot-validation.parquet"
    titles = {
        title_key(t)
        for b in pq.ParquetFile(dev).iter_batches(columns=["context"])
        for row in b.column(0).to_pylist()
        for t in row["title"]
    }
    for name in ("dev-v2.0.json", "train-v2.0.json"):
        titles.update(
            title_key(a["title"]) for a in json.loads((cache / name).read_bytes())["data"]
        )
    return titles


def screen(folder, key):
    import pyarrow.parquet as pq

    cache = folder.parent
    file = pq.ParquetFile(anchor_sources.source(folder / "source", key))
    distill.setup(cache, cache / "arc-easy-4160597d.parquet")
    tok = distill.tokenizer
    blocked = exclusions(cache)
    table, counts = [], Counter()
    path = folder / (key + ".u16")
    with path.open("xb") as out:
        for batch in file.iter_batches(batch_size=256, use_threads=False):
            rows = []
            for article in batch.to_pylist():
                i = counts["articles"]
                counts["articles"] += 1
                title = article["title"].strip()
                if (
                    not 2 <= len(title) <= 90
                    or title_key(title) in blocked
                    or title.startswith("List of")
                ):
                    counts["skip_title"] += 1
                    continue
                ranked = []
                for j, line in enumerate(article["text"].splitlines()):
                    value = score(line)
                    if value > 0:
                        ranked.append((value, j, line))
                for value, j, line in sorted(ranked, key=lambda x: -x[0])[:3]:
                    if distill.heldout.matches(line):
                        counts["heldout"] += 1
                        continue
                    prefix = distill.fingerprint(" ".join(sources.words(line)[:32]).encode())
                    rows.append((value, i, j, prefix, f"[{title}] {line}"))
            if not rows:
                continue
            tokens = tok.encode([x[-1] for x in rows], add_bos=True, add_eos=True, num_threads=2)
            for (value, i, j, prefix, _), ids in zip(rows, tokens, strict=True):
                if not 64 <= len(ids) <= 768 or tok.unk_id() in ids:
                    continue
                table.append((value, out.tell() // 2, len(ids), i, j, prefix))
                out.write(np.asarray(ids, dtype="<u2").tobytes())
                counts["eligible"] += 1
                counts["tokens"] += len(ids)
    index = path.with_suffix(".idx")
    np.asarray(table, dtype=INDEX).tofile(index)
    info = dict(counts, index=local.file_hash(index), sha256=local.file_hash(path))
    pack.atomic(path.with_suffix(".json"), pack.canonical(info))
    print(key, counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="CACHE/anchor1b")
    parser.add_argument("--shards", choices=WIKI, nargs="+", default=WIKI)
    args = parser.parse_args()
    os.umask(0o077)
    with ProcessPoolExecutor(4) as pool:
        jobs = [pool.submit(screen, args.folder, key) for key in args.shards]
        for job in jobs:
            job.result()
