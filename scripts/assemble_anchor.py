# SPDX-License-Identifier: Apache-2.0
"""Anchor: keep Trace, replace 60M FAQ and 80M background targets in Distill500."""

import argparse
import json
import os
import sys
from itertools import batched, chain, islice
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import anchor_prose
import anchor_sources
import assemble_distill500 as previous
from distill500 import local, pack, reading
from relay_reader import MARK, base, read_frames

RECIPE = "format-anchor1b"
PRIOR = json.loads((base.published.META / "distill500/inputs.json").read_bytes())
SPANS = {
    "adv": 650_000,
    "syn": 31_350_000,
    "human": 4_000_000,
    "removed": 9_000_000,
    "select": 4_000_000,
    "faq": 5_000_000,
    "link": 3_000_000,
    "end": 3_000_000,
}
WIKI = {"simple": 10_000_000, "english": 70_000_000}
BACKGROUND = {"fineweb-edu-dedup": 45_000_000, "cosmopedia-v2": 31_396_688}


def write_group(output, group):
    for ids in group:
        output.write(len(ids).to_bytes(2, "little"))
        output.write(ids.tobytes())


def retained(cache, output):
    path = reading.checked(cache / "distill500/build/lessons.u16", PRIOR["lessons_sha256"])
    records = iter(read_frames(np.memmap(path, dtype="<u2", mode="r")))
    kept = {}
    # The manifest is sorted by key; the frames follow the original build order.
    for name in previous.NEW:
        section = PRIOR["sections"][name]
        pool = islice(records, section["lessons"])
        quota = section["targets"] - (sum(SPANS.values()) if name == "faq" else 0)
        count = total = 0
        # Distill500 is already in ranked order except for its exact-budget tail.
        selected = previous.exact(((len(x), x) for x in pool), quota) if name == "faq" else pool
        for row in selected:
            write_group(output, [row])
            total += len(row)
            count += 1
        for _ in pool:
            pass
        if total != quota:
            raise ValueError("incomplete retained lessons")
        kept[name] = {"targets": total, "records": count}
    if next(records, None) is not None:
        raise ValueError("unexpected records")
    return kept


def ordered_pairs(records, width, rng):
    groups = list(batched(records, width))
    if not groups or len(groups[-1]) != width:
        raise ValueError("incomplete pair")
    for i in rng.permutation(len(groups)):
        group = groups[i]
        n = sum(map(len, group))
        if n <= 1024:
            yield n, group


def spans(folder, output):
    candidates = json.loads((folder / "inputs.json").read_bytes())
    info = {}
    for i, (name, quota) in enumerate(SPANS.items()):
        meta = candidates[name]
        path = reading.checked(folder / (name + ".u16"), meta["sha256"])
        pool = read_frames(np.memmap(path, dtype="<u2", mode="r"))
        width = 1 if name in ("adv", "syn") else 2
        ranked = ordered_pairs(pool, width, np.random.default_rng(822 + i))
        count = total = marked = 0
        for group in previous.exact(ranked, quota):
            write_group(output, group)
            count += 1
            total += sum(map(len, group))
            marked += sum(int(np.count_nonzero(x >= MARK)) for x in group)
        info[name] = {
            "targets": total,
            "groups": count,
            "records": count * width,
            "marked": marked,
            "pool": meta,
        }
    return info


def encyclopedia(folder, output, ledger, keys, quota, seen):
    data = []
    index = []
    counts = {}
    for name in keys:
        meta = json.loads((folder / (name + ".json")).read_bytes())
        path = reading.checked(folder / (name + ".u16"), meta["sha256"])
        idx = reading.checked(path.with_suffix(".idx"), meta["index"])
        data.append(np.memmap(path, dtype="<u2", mode="r"))
        index.append(np.fromfile(idx, dtype=anchor_prose.INDEX))
        counts[name] = meta
    tables = np.concatenate(index)
    origins = np.repeat(np.arange(len(keys)), [len(a) for a in index])

    def ranked():
        for i in np.argsort(-tables["score"], kind="stable"):
            item = tables[i]
            prefix = item["prefix"].tobytes()
            if prefix in seen:
                continue
            seen.add(prefix)
            n = int(item["n"])
            start = int(item["offset"])
            origin = origins[i]
            yield n, (keys[origin], item, data[origin][start : start + n])

    count = total = score = 0
    for key, item, doc in previous.exact(ranked(), quota):
        if len(doc) != item["n"] or doc[0] != 1 or doc[-1] != 2 or doc.max() >= MARK:
            raise ValueError("invalid paragraph")
        write_group(output, [doc])
        ledger.write(f"{key}\t{item['row']}\t{item['line']}\n")
        count += 1
        total += len(doc)
        score += int(item["score"])
    return {"targets": total, "records": count, "pool": counts, "score_sum": score}


def build(folder):
    cache = folder.parent
    out = folder / "build"
    out.mkdir(mode=0o700)
    path = out / "anchor.u16"
    source = out / "passages.tsv"
    wiki = {}
    with path.open("xb") as output, source.open("x", encoding="ascii", newline="\n") as ledger:
        kept = retained(cache, output)
        print("retained", kept, flush=True)
        qa = spans(folder / "spans", output)
        print("new QA", sum(x["records"] for x in qa.values()), flush=True)
        seen = set()
        for key, quota in WIKI.items():
            keys = anchor_prose.WIKI[:1] if key == "simple" else anchor_prose.WIKI[1:]
            wiki[key] = encyclopedia(folder, output, ledger, keys, quota, seen)
            print(key, wiki[key]["records"], flush=True)
    pinned, prose = previous.prior(cache)
    background = list(
        chain.from_iterable(
            previous.exact(((len(x), x) for x in prose[key] if len(x) <= 1024), quota)
            for key, quota in BACKGROUND.items()
        )
    )
    framed = np.memmap(path, dtype="<u2", mode="r")
    result = base.pack_rows(
        out / RECIPE,
        cache / "balanced-reader/format-balanced1b",
        np.concatenate([*pinned, framed]),
        background,
    )
    expected = PRIOR["run"]["marked"] + sum(x["marked"] for x in qa.values())
    if (
        result["run"]["marked"] != expected
        or expected >= 4_000_000
        or result["run"]["targets"] != 10**9
    ):
        raise ValueError("budget mismatch")
    info = {
        "format": "mindseed/anchor-v1",
        "previous": PRIOR["run"]["sha256"],
        "sources": local.file_hash(anchor_sources.MANIFEST),
        "retained": kept,
        "background": BACKGROUND,
        "spans": qa,
        "wiki": wiki,
        "sha256": local.file_hash(path),
        "passages_sha256": local.file_hash(source),
        **result,
    }
    pack.atomic(out / "inputs.json", pack.canonical(info))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    build(args.folder)
