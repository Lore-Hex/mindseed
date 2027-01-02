# SPDX-License-Identifier: Apache-2.0
"""Extract intact lessons from FinePhrase originals. Teacher text ranks, never supplies, new targets."""

import argparse
import json
import os
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import sentencepiece as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import distill500 as d
import screen_blind
from distill500 import fetch, fingerprint, local, pack, reading

SPEC = json.loads((fetch.MANIFEST.parent / "inputs.json").read_bytes())
LEDGER = np.dtype([("shard", "V32"), ("row", "<u4")])
INDEX = np.dtype(
    [
        ("row", "<u4"),
        ("offset", "<u8"),
        ("n", "<u2"),
        ("score", "<i4"),
        ("host", "V12"),
        ("doc", "V16"),
        ("parent", "V16"),
        ("support", "<u2"),
    ]
)
META = re.compile(
    r"\b(?:the (?:document|author|writer|article|passage|provided text)|"
    r"(?:this|the following) (?:tutorial|guide|document|article)|"
    r"step.by.step (?:guide|tutorial)|the (?:above|following) (?:image|figure|text)|"
    r"according to the (?:text|passage)|not (?:specified|mentioned|provided)|"
    r"learning objectives|key takeaways|frequently asked questions)\b",
    re.IGNORECASE,
)
LIST = re.compile(r"(?m)^\s*(?:[*#>-]+|\d+[.)]|step \d+:?)\s+", re.IGNORECASE)
WORDS = re.compile("[a-z]{5,}")
STOP = {
    "these",
    "those",
    "there",
    "where",
    "which",
    "their",
    "would",
    "could",
    "should",
    "might",
    "about",
    "through",
    "other",
    "being",
    "while",
    "after",
    "before",
    "often",
    "always",
    "different",
    "following",
    "because",
    "first",
    "second",
}


def terms(text):
    return set(WORDS.findall(text.lower())) - STOP


def agreement(subject, reference):
    """Share of the subject's distinct content terms that recur in the other view."""
    return len(subject & reference) * 1000 // max(1, len(subject))


def keep_score(teacher, source):
    # Penalize generic outlines and unsourced vocabulary, not the presence of questions.
    support = agreement(terms(teacher), terms(source))
    penalty = 350 * bool(META.search(teacher)) + 180 * (teacher[-1] not in '.!?)"')
    penalty += min(8, len(LIST.findall(teacher))) * 25
    penalty += 160 * (teacher.count("**") > 12)
    score = support + 45 * min(5, len(set(d.EXPLAIN.findall(teacher.lower())))) - penalty
    return score, support


def extract(row, teacher):
    if not teacher or row["language"] != "en" or row["score"] < 3:
        return
    candidate = screen_blind.best(row["text"])
    if not candidate:
        return
    quality, text = candidate
    if quality < 55 or META.search(text) or d.JUNK.search(text) or not text[0].isupper():
        return
    # Teacher salience is only a proxy. A false teacher claim cannot insert a new sentence.
    subject, guide = terms(text), terms(teacher)
    if len(subject & guide) < 5:
        return
    support = agreement(subject, guide)
    if support < 180:
        return
    score = 9 * quality + min(support, 700) + int((row["score"] - 3) * 150)
    return text, score, support


def scan(job):
    import pyarrow.parquet as pq

    cache, i, item, prior = job
    folder = cache / "focus1b/screen"
    stem = folder / f"{i:02}"
    tok = sp.SentencePieceProcessor(
        model_file=str(reading.checked(cache / "ms-50m-1b/tokenizer.model", d.published.VOCAB_PIN))
    )
    key = item["sha256"]
    path = fetch.checked(cache / "distill500/source" / (key + ".parquet"), item)
    table = pq.ParquetFile(path)
    stats = Counter()
    old, new = [], []
    columns = ["language", "text", "score", "token_count", "url", "id", "rollout_results"]
    with stem.with_suffix(".u16").open("xb") as f:
        for batch in table.iter_batches(512, columns=columns, use_threads=False):
            group = []
            for row in batch.to_pylist():
                line = stats["rows"]
                stats["rows"] += 1
                stats["source_tokens"] += row["token_count"]
                answers = row["rollout_results"]
                if not answers or answers[0]["finish_reason"] != "stop":
                    continue
                teacher = (answers[0]["text"] or "").strip()
                if line in prior:
                    score, support = keep_score(teacher, row["text"])
                else:
                    result = extract(row, teacher)
                    if not result:
                        continue
                    text, score, support = result
                try:
                    host = urlsplit(row["url"]).hostname
                except ValueError:
                    host = None
                if not host:
                    continue
                fields = (
                    score,
                    fingerprint(host.removeprefix("www.").encode())[:12],
                    fingerprint(row["id"].encode()),
                    fingerprint(" ".join(d.sources.words(row["text"])).encode()),
                    support,
                )
                if line in prior:
                    old.append((line, 0, 0, *fields))
                else:
                    group.append((text, line, fields))
            if not group:
                continue
            ids = tok.encode([s for s, _, _ in group], num_threads=1, add_bos=True, add_eos=True)
            for (_, line, fields), seq in zip(group, ids, strict=True):
                if 96 <= len(seq) <= 850 and tok.unk_id() not in seq:
                    new.append((line, f.tell() // 2, len(seq), *fields))
                    f.write(np.asarray(seq, dtype="<u2").tobytes())
                    stats["candidates"] += 1
                    stats["targets"] += len(seq)
    if len(old) != len(prior):
        raise ValueError("missing original parent")
    for records, ext in ((old, ".prior"), (new, ".idx")):
        np.asarray(records, dtype=INDEX).tofile(stem.with_suffix(ext))
    stats["source"] = key
    for ext in (".prior", ".idx", ".u16"):
        stats[ext] = local.file_hash(stem.with_suffix(ext))
    return stats


def source_rows(cache):
    if local.file_hash(fetch.MANIFEST) != SPEC["sources"]:
        raise ValueError("source manifest changed")
    path = cache / "distill500/build/sources.bin"
    return np.fromfile(reading.checked(path, SPEC["source_ledger_sha256"]), LEDGER)


def screen(cache, workers):
    folder = cache / "focus1b/screen"
    folder.mkdir(parents=True, mode=0o700)
    prior = source_rows(cache)
    jobs = []
    for i, item in enumerate(fetch.entries()):
        rows = prior["row"][prior["shard"] == np.void(bytes.fromhex(item["sha256"]))]
        jobs.append((cache, i, item, set(rows.tolist())))
    if sum(len(j[3]) for j in jobs) != len(prior):
        raise ValueError("incomplete or repeated prior source")
    with ProcessPoolExecutor(workers) as pool:
        info = []
        for x in pool.map(scan, jobs):
            info.append(x)
            print(len(info), x["rows"], x["candidates"], x["targets"], flush=True)
    pack.atomic(folder / "screen.json", pack.canonical(info))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=8)
    args = parser.parse_args()
    screen(args.cache, args.workers)
