# SPDX-License-Identifier: Apache-2.0
"""Select existing teacher explanations for Boundary without repeating long phrases."""

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import assemble_focus as parent
import assemble_reason as reason
import bench_8gpu as gpu
import numpy as np
from distill500 import pack, reading

NAME = "format-clarity1b"
DATA = Path(__file__).resolve().parents[1] / "data"
SOURCES = {
    "worked": (
        "clarity1b/orca.parquet",
        "38513af71b04e2f710c6cd98f750bf72a87b7a4da1804caaa76f898585c1cfaf",
        30_000_000,
    ),
    "textbook": (
        "cosmopedia-v2.parquet",
        "5a25721146377d6e7f288c244e991df93e672b8cc3e535fd4aac5da4cdb1491d",
        80_000_000,
    ),
}


def phrases(ids, width, stride=1):
    """Fixed-width token strings; equal byte strings iff the token spans are identical."""
    n = len(ids) - width + 1
    if n < 1:
        return []
    raw = np.ascontiguousarray(ids, dtype="<u2")
    return np.ndarray((n,), buffer=raw, dtype=f"S{2 * width}", strides=(2,))[::stride].tolist()


def index_parent(cache):
    # An exact match of 15 tokens within a parent window always contains a
    # 10-token match at a multiple of six. Inspect EVERY offset in candidates.
    seen = set()
    for rank in range(gpu.GPUS):
        ids, _ = load_parent(cache, rank)
        data = (ids[:, :, 1:] % gpu.VOCAB).reshape(-1)
        for start in range(0, len(data), 3_000_000):
            seen.update(phrases(data[start : start + 3_000_009], 10, 6))
        print("parent", rank, len(seen), flush=True)
    return seen


def load_parent(cache, rank):
    return gpu.stage_cached(
        cache / "boundary1b/build" / gpu.BOUNDARY,
        {"root": gpu.public_root(gpu.BOUNDARY)},
        rank,
        gpu.STEPS,
    )


def ranked(cache, section):
    import clarity_lessons as lessons
    import pyarrow.parquet as pq

    filename, sha, _ = SOURCES[section]
    src = pq.ParquetFile(reading.checked(cache / filename, sha))
    columns = ["question", "answer"] if section == "worked" else ["text"]
    extract = lessons.worked if section == "worked" else lessons.textbook
    ordered = []
    index = 0
    for part in src.iter_batches(columns=columns, batch_size=2048):
        for fields in zip(*(c.to_pylist() for c in part.columns), strict=True):
            if all(fields):
                ordered.extend((score, index, text) for score, text in extract(*fields))
            index += 1
    ordered.sort(key=lambda x: -x[0])
    print(section, index, "parents", len(ordered), "candidates", flush=True)
    return ordered, index


def check_phrase(ids, old, chosen):
    if not old.isdisjoint(phrases(ids, 10)):
        return "parent_overlap", []
    return check_repeats(ids, chosen)


def check_repeats(ids, chosen):
    spans = phrases(ids, 12)
    if len(set(spans)) != len(spans) or not chosen.isdisjoint(spans):
        return "repeated_phrase", []
    return None, spans


def choose(cache, section, slots, held, old, chosen, edits):
    from itertools import batched

    ordered, docs = ranked(cache, section)
    accepted = set()
    stats = Counter()
    history = hashlib.sha256()
    total = 0
    for batch in batched(ordered, 512):
        texts = [t for _, _, t in batch]
        values = parent.d.tokenizer.encode(texts, add_bos=True, add_eos=True, num_threads=6)
        for (score, index, text), row in zip(batch, values, strict=True):
            n = len(row)
            if index in accepted:
                stats["same_source"] += 1
                continue
            if not 80 <= n <= gpu.LENGTH or min(row[1:-1]) < 3:
                stats["encoding"] += 1
                continue
            if not slots.get(n):
                stats["unmatched_length"] += 1
                continue
            ids = np.asarray(row, dtype="<u2")
            issue, spans = check_phrase(ids[1:-1], old, chosen)
            if issue:
                stats[issue] += 1
                continue
            if held(text):
                stats["held"] += 1
                continue
            _, _, key = slots[n].pop()
            if key in edits:
                raise ValueError("duplicate destination")
            edits[key] = ids
            chosen.update(spans)
            accepted.add(index)
            history.update(f"{index}:{score}:".encode() + key + hashlib.sha256(ids).digest())
            total += n
            if len(accepted) % 25000 == 0:
                print(section, len(accepted), total, flush=True)
            if total >= SOURCES[section][2]:
                break
        if total >= SOURCES[section][2]:
            break
    return {
        "source_sha256": SOURCES[section][1],
        "parents": docs,
        "candidates": len(ordered),
        "rejected": dict(stats),
        "records": len(accepted),
        "targets": total,
        "selection_sha256": history.hexdigest(),
    }


def build(cache):
    prior_rows = parent.candidates(cache)[3]
    slots, _, _ = parent.old_slots(cache, prior_rows)
    print("available targets", sum(k * len(v) for k, v in slots.items()), flush=True)
    held = parent.exclusions(cache)
    old = index_parent(cache)
    edits, chosen, sources = {}, set(), {}
    for section in SOURCES:
        sources[section] = choose(cache, section, slots, held, old, chosen, edits)
        print(section, sources[section], flush=True)
    del chosen, old, slots
    if not all(v["records"] for v in sources.values()):
        raise ValueError("missing teacher source")
    info = {
        "sources": sources,
        "records": {k: v["records"] for k, v in sources.items()},
        "targets": {k: v["targets"] for k, v in sources.items()},
        "slots": len(edits),
        "exchange_sha256": reason.exchange_digest(edits.items()),
    }
    changed = 0

    def rank(i):
        nonlocal changed
        ids, valid = load_parent(cache, i)
        before = ids.copy()
        parent.apply(ids, valid, edits)
        changed += int(np.count_nonzero(ids != before))
        print("rank", i, "remaining", len(edits), flush=True)
        return ids, valid

    out = cache / "clarity1b/build"
    out.mkdir(mode=0o700)
    run = reading.rank_files(
        out / NAME, cache / "boundary1b/build" / gpu.BOUNDARY, rank, compressed=True
    )
    control = parent.CONTROL["run"]
    if edits or any(run[k] != control[k] for k in ("targets", "marked", "distinct_windows")):
        raise ValueError("incomplete exchange")
    report = dict(
        format="mindseed/clarity-v1",
        previous=control["sha256"],
        run=run,
        changed_tokens=changed,
        **info,
    )
    pin = DATA / "clarity1b/inputs.json"
    if pin.exists() and report != json.loads(pin.read_bytes()):
        raise ValueError("incorrect rebuild")
    pack.atomic(out / "inputs.json", pack.canonical(report))
    print(report, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if args.audit:
        reason.audit(args.cache, name=NAME, parent=gpu.BOUNDARY)
    else:
        build(args.cache)
