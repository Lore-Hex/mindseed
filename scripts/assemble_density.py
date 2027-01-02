# SPDX-License-Identifier: Apache-2.0
"""Fit intact, high-density lessons into the identical Boundary loss layout."""

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict, deque
from pathlib import Path

import assemble_focus as parent
import assemble_reason as reason
import bench_8gpu as gpu
import numpy as np
import prepare_density as prep
from assemble_clarity import DATA, check_repeats, load_parent, phrases
from distill500 import pack, reading

NAME = "format-density1b"
LIMIT = 380_000_000
BANK = "53aa347f1656ad059abe0571ed7b297e03ab7b2c747ea6d8a423194a82852dd2"
# Boundary's single non-tutorial record overlapping the internal loss bank.
OVERLAP = bytes.fromhex("4a204012fc25213e8eaaa8f5a05bd839baa8cf75566ced65e2875f6482f02927")


class ParentIndex:
    """Exact 15-token overlap via a sampled 10-token anchor plus five neighbors."""

    def __init__(self):
        self.context = {}
        self.extra = defaultdict(set)

    def add(self, ids):
        # In any 15 consecutive tokens, one of the first six is aligned to stride 6.
        # Pad with an out-of-vocab ID so shorter edge contexts can never match.
        raw = np.pad(np.asarray(ids, dtype="<u2"), 5, constant_values=65535)
        count = len(range(0, len(ids) - 9, 6))
        if not count:
            return
        windows = np.ndarray((count,), buffer=raw, dtype="V40", strides=(12,))
        for start in range(0, count, 250000):
            for block in windows[start : start + 250000].tolist():
                anchor = block[10:30]
                if self.context.setdefault(anchor, block) != block:
                    self.extra[anchor].add(block)

    def matches(self, ids):
        if len(ids) < 15:
            return False
        raw = np.ascontiguousarray(ids, dtype="<u2")
        keys = np.ndarray((len(ids) - 9,), buffer=raw, dtype="V20", strides=(2,)).tolist()
        if self.context.keys().isdisjoint(keys):
            return False
        data = raw.tobytes()
        for i, key in enumerate(keys):
            block = self.context.get(key)
            if block is None:
                continue
            for left in range(max(0, i + 15 - len(ids)), min(5, i) + 1):
                p, q = 2 * (i - left), 2 * (5 - left)
                span = data[p : p + 30]
                if block[q : q + 30] == span or any(
                    b[q : q + 30] == span for b in self.extra.get(key, ())
                ):
                    return True
        return False


def index_parent(cache):
    index = ParentIndex()
    for rank in range(gpu.GPUS):
        ids, _ = load_parent(cache, rank)
        index.add((ids[:, :, 1:] % gpu.VOCAB).reshape(-1))
        print("parent", rank, len(index.context), flush=True)
    return index


def destinations(cache):
    slots, _, _ = parent.old_slots(cache, parent.candidates(cache)[3], max_keep=2**31 - 1)
    ids, valid = load_parent(cache, 7)
    doc = ids[1462, 10, 641:978]
    if (
        valid[1462, 10] < 977
        or hashlib.sha256(doc).digest() != OVERLAP
        or doc[0] != 1
        or doc[-1] != 2
        or doc.max() >= gpu.VOCAB
        or any(key == OVERLAP for _, _, key in slots[len(doc)])
    ):
        raise ValueError("unexpected validation overlap position")
    slots[len(doc)].append((-1, -1, OVERLAP))
    return slots


class Fit:
    """Use a slot of the right length, or pair with a previously unmatched record."""

    def __init__(self, slots):
        self.slots = slots
        self.available = sum(1 << int(n) for n, rows in slots.items() if rows)
        self.pending = defaultdict(deque)
        self.lengths = 0
        self.reserved = 0

    def match(self, n):
        if self.available & (1 << n):
            return n
        choices = (self.available >> n) & self.lengths
        if choices:
            return n + choices.bit_length() - 1
        return 0

    def place(self, lesson, size):
        n = len(lesson[0])
        if not size:
            self.pending[n].append(lesson)
            self.lengths |= 1 << n
            self.reserved += n
            return None
        group = [lesson]
        if n != size:
            m = size - n
            group.insert(0, self.pending[m].popleft())
            self.reserved -= m
            if not self.pending[m]:
                self.lengths &= ~(1 << m)
        _, _, key = self.slots[size].pop()
        if not self.slots[size]:
            self.available &= ~(1 << size)
        return key, group


def ranked(root, stats):
    # Stable index order and source order make the ranking independent of worker speed.
    chunks = []
    data = {}
    for i, key in enumerate(prep.INPUTS):
        meta = prep.load(root, key)
        stats[key] = meta
        index = np.fromfile(root / f"{key}.idx", dtype=prep.INDEX)
        if len(index) != meta["candidates"] or not len(index):
            raise ValueError("empty or truncated candidate index")
        data[key] = np.memmap(root / f"{key}.u16", dtype="<u2", mode="r")
        if len(data[key]) != meta["tokens"]:
            raise ValueError("truncated token buffer")
        extended = np.empty(len(index), dtype=prep.INDEX.descr + [("source", "u2")])
        for col in prep.INDEX.names:
            extended[col] = index[col]
        extended["source"] = i
        chunks.append(extended)
    rows = np.concatenate(chunks)
    del chunks
    keys = tuple(prep.INPUTS)
    for i in np.argsort(-rows["score"], kind="stable"):
        score, row, n, start, source = rows[i].tolist()
        key = keys[source]
        yield data[key][start : start + n], key, row, score


def select(cache):
    fit = Fit(destinations(cache))
    bank = reading.checked(cache / "boundary1b/build" / gpu.BOUNDARY / "heldout.u16", BANK)
    old = index_parent(cache)
    protected = set()
    for row in np.fromfile(bank, dtype="<u2").reshape(24, 1025):
        protected.update(phrases(row, 10))
    chosen, edits, stats = set(), {}, {}
    used = set()
    rejected, records, targets, scores = Counter(), Counter(), Counter(), Counter()
    history = hashlib.sha256()
    total = 0
    for lesson in ranked(cache / "density1b/screen", stats):
        ids, key, row, _score = lesson
        n = len(ids)
        if (key, row) in used:
            rejected["same_source"] += 1
            continue
        size = fit.match(n)
        if not size and (fit.reserved >= 40_000_000 or fit.available.bit_length() <= n + 80):
            rejected["no_space"] += 1
            continue
        if not protected.isdisjoint(phrases(ids[1:-1], 10)) or old.matches(ids[1:-1]):
            rejected["parent_overlap"] += 1
            continue
        issue, spans = check_repeats(ids[1:-1], chosen)
        if issue:
            rejected[issue] += 1
            continue
        # Reserve uniqueness for any potential partner as well, even if never placed.
        used.add((key, row))
        chosen.update(spans)
        result = fit.place(lesson, size)
        if not result:
            continue
        dst, group = result
        if dst in edits:
            raise ValueError("duplicate destination")
        edits[dst] = np.concatenate([a[0] for a in group]) if len(group) > 1 else ids
        for body, source, index, value in group:
            history.update(
                f"{source}:{index}:{value}:".encode() + dst + hashlib.sha256(body).digest()
            )
            targets[source] += len(body)
            records[source] += 1
            scores[source] += value
        total += size
        if len(edits) % 25000 == 0:
            print("slots", len(edits), "tokens", total, "reserved", fit.reserved, flush=True)
        if total >= LIMIT:
            break
    if OVERLAP not in edits or set(records) != set(prep.INPUTS):
        raise ValueError("unresolved loss overlap or missing training source")
    info = {
        "sources": stats,
        "records": dict(records),
        "targets": dict(targets),
        "score_sum": dict(scores),
        "slots": len(edits),
        "rejected": dict(rejected),
        "unused_reserve": fit.reserved,
        "selection_sha256": history.hexdigest(),
        "exchange_sha256": reason.exchange_digest(edits.items()),
    }
    return edits, info


def build(cache):
    edits, info = select(cache)
    changed = 0

    def rank(i):
        nonlocal changed
        ids, valid = load_parent(cache, i)
        before = ids.copy()
        parent.apply(ids, valid, edits, allow_multiple=True)
        changed += int(np.count_nonzero(ids != before))
        print("rank", i, "remaining", len(edits), flush=True)
        return ids, valid

    out = cache / "density1b/build"
    out.mkdir(mode=0o700)
    run = reading.rank_files(
        out / NAME, cache / "boundary1b/build" / gpu.BOUNDARY, rank, compressed=True
    )
    control = parent.CONTROL["run"]
    if edits or any(run[k] != control[k] for k in ("targets", "marked", "distinct_windows")):
        raise ValueError("incomplete exchange")
    report = dict(
        format="mindseed/density-v1",
        previous=control["sha256"],
        run=run,
        changed_tokens=changed,
        **info,
    )
    pin = DATA / "density1b/inputs.json"
    if pin.exists() and report != json.loads(pin.read_bytes()):
        raise ValueError("incorrect rebuild")
    pack.atomic(out / "inputs.json", pack.canonical(report))
    print(run["sha256"], report["targets"], changed, flush=True)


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
