# SPDX-License-Identifier: Apache-2.0
"""Mine weak sentence-selection labels from teacher FAQs, keeping only source quotations."""

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import distill500 as distill
from distill500 import JUNK, fetch, local, pack, sources
from evidence_tasks import evidence_prompt

WORD = re.compile(r"[a-z0-9]+")
BREAK = re.compile(r"(?<=[.!?])\s+|\n+")
PREFIX = re.compile(r"^\s*(?:(?:\d+[.):]|q\d*[:.]|question\s*\d*[:.]|faq:|-)\s*)+", re.IGNORECASE)
SKIP = set(
    """
a an the and in by as is on to of or are was were how can do does when what where which how
why who whom whose that this them there some such for their with have from about could would they
than has had his her these its into should will you your may many more each other only any both
been our such also all like through here explain did""".split()  # noqa: SIM905
)


def questions(text):
    lines = text.replace("*", "").replace("#", "").splitlines()
    prev = None
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.endswith("?"):
            q = PREFIX.sub("", line).strip()
            prev = q if 18 <= len(q) <= 180 and q.count("?") == 1 and not JUNK.search(q) else None
        elif prev:
            if len(line) >= 25:
                yield prev, line[:500]
            prev = None


def content(s):
    return {w for w in WORD.findall(s.lower()) if w not in SKIP and len(w) >= 3}


def candidate(origin, generated):
    pairs = list(questions(generated))
    if not pairs:
        return
    lines = list(
        dict.fromkeys(
            line.strip()
            for line in BREAK.split(origin)
            if 50 <= len(line) <= 420
            and line[0].isupper()
            and line[-1] in ".!"
            and "?" not in line
            and not JUNK.search(line)
        )
    )
    if len(lines) < 3:
        return
    words = [content(line) for line in lines]
    best = None
    for q, a in pairs[:12]:
        query = content(q)
        novel = content(a) - query
        if (
            len(query) < 2
            or len(novel) < 3
            or re.search(r"\b(?:document|passage|text above|this article)\b", q, re.IGNORECASE)
        ):
            continue
        scores = [(len(query & w), len(novel & w)) for w in words]
        top = max(range(len(lines)), key=lambda i: sum(scores[i]))
        qn, an = scores[top]
        if qn < 2 or qn * 2 < len(query) or an < 3 or an * 4 < len(novel):
            continue
        # Require more than topic similarity. An answer phrase must be in the source.
        source = " " + " ".join(WORD.findall(lines[top].lower())) + " "
        answer = WORD.findall(a.lower())
        if not any(
            " " + " ".join(answer[j : j + 4]) + " " in source
            and novel.intersection(answer[j : j + 4])
            for j in range(len(answer) - 3)
        ):
            continue
        foils = [
            i for i, (x, y) in enumerate(scores) if i != top and y < an / 2 and x + y <= qn + an - 2
        ]
        if len(foils) < 2:
            continue
        foils.sort(key=lambda i: scores[i][0], reverse=True)
        score = 300 * qn // len(query) + 400 * an // len(novel) + min(300, 20 * an + 10 * qn)
        if best is None or score > best[0]:
            best = (score, q, lines[top], lines[foils[0]], lines[foils[1]])
    return best


def exercise(match, position):
    _, q, right, a, b = match
    lines = [a, b]
    lines.insert(position, right)
    return evidence_prompt(lines, q), str(position + 1)


def screen(root, item, wait):
    import pyarrow.parquet as pq

    key = item["sha256"]
    folder = root / "cards"
    receipt = folder / (key + ".json")
    if receipt.exists():
        return json.loads(receipt.read_bytes())
    source = root / "source" / (key + ".parquet")
    until = time.monotonic() + wait
    while not source.exists() and time.monotonic() < until:
        time.sleep(2)
    file = pq.ParquetFile(fetch.checked(source, item))
    counts = Counter()
    index = []
    path, table = folder / (key + ".u16"), folder / (key + ".idx")
    tok = distill.tokenizer
    with path.open("wb") as f:
        for batch in file.iter_batches(batch_size=512, use_threads=False):
            for row in batch.to_pylist():
                counts["rows"] += 1
                answers = row["rollout_results"]
                if row["language"] != "en" or not answers or answers[0]["finish_reason"] != "stop":
                    continue
                match = candidate(row["text"], answers[0]["text"] or "")
                if not match:
                    continue
                position = int.from_bytes(distill.fingerprint(row["id"].encode())[:4], "little") % 3
                prompt, label = exercise(match, position)
                if distill.heldout.matches(prompt) or distill.heldout.matches(row["text"]):
                    counts["held_out"] += 1
                    continue
                meta = distill.metadata(
                    row, sources.words(row["text"]), sources.words(prompt), match[0]
                )
                if not meta:
                    continue
                x = tok.encode(prompt, add_bos=True)
                y = tok.encode(label, add_eos=True)
                if len(x) + len(y) > distill.WIDTH or tok.unk_id() in x:
                    continue
                # The selector learns from every example; only one quarter get extra loss.
                mark = distill.reading.MARK if meta[1][-1] < 64 else 0
                tokens = x + [i + mark for i in y]
                index.append(
                    (
                        match[0] + int(row["score"] * 120),
                        len(tokens),
                        f.tell() // 2,
                        counts["rows"] - 1,
                        *meta,
                    )
                )
                f.write(np.asarray(tokens, dtype="<u2").tobytes())
                counts["eligible_tokens"] += len(tokens)
    np.asarray(index, dtype=distill.INDEX).tofile(table)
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
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--wait", type=int, default=0)
    args = parser.parse_args()
    os.umask(0o077)
    (args.root / "cards").mkdir(exist_ok=True)
    with ProcessPoolExecutor(
        args.jobs, initializer=distill.setup, initargs=(args.cache, args.arc)
    ) as pool:
        jobs = [
            pool.submit(screen, args.root, item, args.wait)
            for item in fetch.entries()
            if item["path"].startswith("faq/")
        ]
        for i, job in enumerate(as_completed(jobs), 1):
            result = job.result()
            print(i, result["path"], result["eligible_tokens"], flush=True)


if __name__ == "__main__":
    main()
