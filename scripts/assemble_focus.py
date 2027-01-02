# SPDX-License-Identifier: Apache-2.0
"""Replace weak whole rewrites in Boundary without moving other targets or loss masks."""

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import bench_8gpu as gpu
import focus_passages as focus
from focus_passages import SPEC, d, fetch, local, pack, reading
from relay_reader import read_frames

RECIPE = gpu.FOCUS
ANCHOR = json.loads((fetch.MANIFEST.parent.parent / "anchor1b/inputs.json").read_bytes())
CONTROL = json.loads((fetch.MANIFEST.parent.parent / "boundary1b/inputs.json").read_bytes())
MIN_NEW = 1000
MAX_KEEP = 450
HOST_CAP = 125_000
CLUTTER = re.compile(
    r"^((in |for )(that|this|the latter) case|as we saw|as mentioned|similarly|"
    r"another (reason|example)|at this point|in other words|for more information)\b|"
    r"\b(?:download|file type|file size|view full|pdf|sign up|online store|"
    r"skip to|cookie settings|click on|visit our|watch the video|contact us|"
    r"as (?:described|shown|noted) (?:above|below)|image credit|"
    r"on this page|in this section|all posts|the (?:following|above) (?:link|diagram))\b|"
    r"\b(?:the|to|and|with|for|from|of|its|is|or|in)\.$|_{2,}",
    re.IGNORECASE,
)


def textbook_pairs(cache):
    # Fixed support model, trained only on pre-existing Cosmopedia pretraining data.
    info = json.loads((fetch.MANIFEST.parent.parent / "balanced-reader/inputs.json").read_bytes())
    path = cache / "balanced-reader/cosmopedia-v2.u16"
    pin = info["background"]["cosmopedia-v2"]["sha256"]
    seq = np.fromfile(reading.checked(path, pin), dtype="<u2", count=32_000_000).astype(np.int32)
    if len(seq) != 32_000_000 or seq.max() >= gpu.VOCAB:
        raise ValueError("invalid textbook sample")
    counts = np.bincount(seq[:-1] * gpu.VOCAB + seq[1:], minlength=gpu.VOCAB**2)
    return (counts >= 2).reshape(gpu.VOCAB, gpu.VOCAB)


def unsupported(ids, pairs):
    # Look at local bursts as well as the average, so a tidy first paragraph
    # cannot hide pasted navigation or a corrupted table in the last one.
    seq = ids[1:-1]
    bad = ~pairs[seq[:-1], seq[1:]]
    sums = np.empty(len(seq), dtype=np.int32)
    sums[0] = 0
    np.cumsum(bad, out=sums[1:])
    return int(sums[-1]) * 1000 // len(bad), int((sums[32:] - sums[:-32]).max())


def candidates(cache):
    folder = cache / "focus1b/screen"
    receipt = folder / "screen.json"
    screens = json.loads(receipt.read_bytes())
    prior, pool, data = [], [], []
    for i, (item, meta) in enumerate(zip(fetch.entries(), screens, strict=True)):
        if item["sha256"] != meta["source"]:
            raise ValueError("source order mismatch")
        for ext, records in ((".prior", prior), (".idx", pool)):
            path = reading.checked(folder / f"{i:02}{ext}", meta[ext])
            records.append(np.fromfile(path, focus.INDEX))
        raw = reading.checked(folder / f"{i:02}.u16", meta[".u16"])
        if raw.stat().st_size != 2 * meta["targets"] or len(pool[-1]) != meta["candidates"]:
            raise ValueError("incomplete shard")
        data.append(np.memmap(raw, mode="r", dtype="<u2"))
    parts = np.repeat(np.arange(len(pool)), [len(p) for p in pool])
    stats = {
        k: sum(x[k] for x in screens) for k in ("rows", "source_tokens", "targets", "candidates")
    }
    stats["sha256"] = local.file_hash(receipt)
    return np.concatenate(pool), parts, data, prior, stats


def old_slots(cache, prior, *, max_keep=MAX_KEEP):
    """Map the verified Distill500 ledger to only those frames retained in Anchor."""
    ledger = focus.source_rows(cache)
    by_slot = np.empty(len(ledger), dtype=focus.INDEX)
    for item, rows in zip(fetch.entries(), prior, strict=True):
        slots = np.flatnonzero(ledger["shard"] == np.void(bytes.fromhex(item["sha256"])))
        ordered = slots[np.argsort(ledger["row"][slots])]
        if not np.array_equal(ledger["row"][ordered], rows["row"]):
            raise ValueError("lineage mismatch")
        by_slot[ordered] = rows

    def frames(path, sha):
        return read_frames(np.memmap(reading.checked(path, sha), mode="r", dtype="<u2"))

    anchor = frames(cache / "anchor1b/build/anchor.u16", ANCHOR["sha256"])
    n = ANCHOR["retained"]["tutorial"]["records"] + ANCHOR["retained"]["faq"]["records"]
    keep = {hashlib.sha256(doc).digest() for doc in islice(anchor, n)}
    if len(keep) != n:
        raise ValueError("repeated or missing frame")
    old = frames(cache / "distill500/build/lessons.u16", SPEC["lessons_sha256"])
    slots, openings = defaultdict(list), set()
    for i, doc in enumerate(
        islice(old, SPEC["sections"]["tutorial"]["lessons"] + SPEC["sections"]["faq"]["lessons"])
    ):
        key = hashlib.sha256(doc).digest()
        if key not in keep:
            continue
        keep.remove(key)
        openings.add(d.fingerprint(doc[:32].tobytes()))
        score = int(by_slot["score"][i])
        if score <= max_keep:
            slots[len(doc)].append((score, i, key))
    if keep:
        raise ValueError("unmatched retained frame")
    for group in slots.values():
        group.sort(reverse=True)
    return slots, openings, by_slot


def exclusions(cache):
    """An exclusion-only screen, never a positive selection or a source of labels."""
    from science_overlap import reasoning_probes, seven_probes

    d.setup(cache, cache / "arc-easy-4160597d.parquet")
    folder = cache / "science-transfer"
    # Short generic stems are unsuitable for negative selection.
    tests = d.sources.Holdout(
        text
        for probes in (seven_probes, reasoning_probes)
        for _, _, text in probes(folder)
        if len(d.sources.words(text)) >= 13
    )
    return lambda text: d.heldout.matches(text) or tests.matches(text)


def select(cache, out):
    table, parts, data, prior, stats = candidates(cache)
    slots, openings, old = old_slots(cache, prior)
    print("eligible slots", sum(n * len(v) for n, v in slots.items()), stats, flush=True)
    held = exclusions(cache)
    pairs = textbook_pairs(cache)
    occupied = set(old["doc"].tolist()) | set(old["parent"].tolist())
    counts, skipped, domains = Counter(), Counter(), Counter()
    middles, endings = set(), set()
    edits = {}
    ledger = out / "exchange.tsv"
    with ledger.open("x", encoding="ascii", newline="\n") as f:
        for ix in np.argsort(-table["score"], kind="stable"):
            row, start, n, score, host, doc, parent, agreement = table[ix].tolist()
            if score < MIN_NEW:
                break
            if not slots[n]:
                skipped["no_same_length"] += 1
                continue
            if doc in occupied or parent in occupied:
                skipped["parent"] += 1
                continue
            if domains[host] + n > HOST_CAP:
                skipped["domain"] += 1
                continue
            shard = int(parts[ix])
            ids = data[shard][start : start + n]
            first = d.fingerprint(ids[:32].tobytes())
            middle = d.fingerprint(ids[n // 2 - 16 : n // 2 + 16].tobytes())
            last = d.fingerprint(ids[-32:].tobytes())
            if first in openings or middle in middles or last in endings:
                skipped["duplicate"] += 1
                continue
            mean, peak = unsupported(ids, pairs)
            if mean > 155 or peak > 12:
                skipped["unusual_pairs"] += 1
                continue
            text = d.tokenizer.decode(ids.tolist())
            if CLUTTER.search(text) or text.count(":") > 3:
                skipped["clutter"] += 1
                continue
            if held(text):
                skipped["held_out"] += 1
                continue
            _, i, key = slots[n].pop()
            edits[key] = ids
            domains[host] += n
            occupied.update((doc, parent))
            openings.add(first)
            middles.add(middle)
            endings.add(last)
            kind = "tutorial" if i < SPEC["sections"]["tutorial"]["lessons"] else "faq"
            counts[kind] += n
            counts["guide_overlap_sum"] += agreement
            f.write(f"{i}\t{shard}\t{row}\t{n}\t{key.hex()}\t{hashlib.sha256(ids).hexdigest()}\n")
    if not edits:
        raise ValueError("no replacement lessons")
    return edits, {
        "screen": stats,
        "exclusions": dict(skipped),
        "replaced": dict(counts),
        "records": len(edits),
        "source_hosts": len(domains),
        "peak_host_targets": max(domains.values()),
        "ledger_sha256": local.file_hash(ledger),
    }


def valid_interior(tokens, allow_multiple):
    special = np.flatnonzero(tokens < 3)
    if not len(special):
        return True
    # The Reason follow-up can place two or three full lessons in one slot.
    return (
        allow_multiple
        and len(special) in (2, 4)
        and 0 < special[0]
        and special[-1] < len(tokens) - 1
        and tokens[special].tolist() == [2, 1] * (len(special) // 2)
        and np.all(special[1::2] == special[::2] + 1)
        and (len(special) == 2 or special[2] > special[1] + 1)
    )


def apply(ids, valid, edits, *, allow_multiple=False):
    # Only replace an entire BOS..EOS record. The previous-window input token
    # must stay valid even when a replacement ends exactly at the right edge.
    targets = ids[:, :, 1:].copy()
    flat = targets.ravel()
    starts = np.flatnonzero(flat == 1)
    stops = np.flatnonzero((flat == 2) | (flat == gpu.VOCAB + 2))
    width = targets.shape[-1]
    for start, j in zip(starts, np.searchsorted(stops, starts), strict=True):
        if j == len(stops) or stops[j] // width != start // width:
            continue
        end = stops[j] + 1
        old = flat[start:end]
        new = edits.pop(hashlib.sha256(old).digest(), None)
        if new is None:
            continue
        if (
            len(new) != len(old)
            or new[0] != 1
            or new[-1] != 2
            or not valid_interior(new[1:-1], allow_multiple)
            or new.max() >= gpu.VOCAB
            or old.max() >= gpu.VOCAB
            or end > start // width * width + valid.flat[start // width]
        ):
            raise ValueError("invalid replacement")
        old[:] = new
    if not np.array_equal(targets >= gpu.VOCAB, ids[:, :, 1:] >= gpu.VOCAB):
        raise ValueError("loss weights changed")
    ids[:, :, 1:] = targets


def build(cache):
    out = cache / "focus1b/build"
    out.mkdir(mode=0o700)
    edits, info = select(cache, out)
    print("selected", info, flush=True)
    source = cache / "boundary1b/build" / gpu.BOUNDARY

    def rank(i):
        ids, valid = gpu.stage_cached(source, {"root": gpu.public_root(gpu.BOUNDARY)}, i, gpu.STEPS)
        apply(ids, valid, edits)
        print("rank", i, "outstanding", len(edits), flush=True)
        return ids, valid

    dest = out / RECIPE
    run = reading.rank_files(dest, source, rank)
    if edits or any(run[k] != CONTROL["run"][k] for k in ("targets", "marked", "distinct_windows")):
        raise ValueError("incomplete exchange")
    receipt = {
        "format": "mindseed/focus-v1",
        "previous": gpu.PUBLIC_RANKS[gpu.BOUNDARY],
        "sources": SPEC["sources"],
        "run": run,
        **info,
    }
    expected = fetch.MANIFEST.parent.parent / "focus1b/inputs.json"
    if run["sha256"] != gpu.PUBLIC_RANKS[RECIPE] or receipt != json.loads(expected.read_bytes()):
        raise ValueError("rebuild differs from the pinned Focus experiment")
    for i in range(gpu.GPUS):
        path = dest / f"rank-{i}.bin"
        with pack.zstd.open(path.with_suffix(".bin.zst"), "xb", level=2) as f:
            f.write(path.read_bytes())
    pack.atomic(out / "inputs.json", pack.canonical(receipt))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    build(parser.parse_args().cache)
