# SPDX-License-Identifier: Apache-2.0
"""Counterfactual worked examples interleaved in the unweighted Boundary slots."""

import argparse
import hashlib
import json
import os
import random
import re
import zlib
from array import array
from collections import Counter, defaultdict
from itertools import batched
from pathlib import Path

import assemble_focus as parent
import assemble_reason as reason
import bench_8gpu as gpu
import numpy as np
from assemble_clarity import DATA, index_parent, load_parent, phrases
from assemble_density import BANK, OVERLAP, destinations
from distill500 import pack, reading

NAME = "format-hinge1b"
HELD_OUT = ("booking_window", "layer")
FAMILY_LIMIT = 8_000_000 // 9
SEED = 1927305
REPAIR = "57231db0adecfc8721e456fab303f844c9528c2cd37f529151ae88571d52880c"
WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def repair(cache, slots):
    # The sole holdout correction is a control, not a new synthetic lesson.
    ids, _ = gpu.stage_cached(
        cache / "density1b/build" / gpu.DENSITY,
        {"root": gpu.public_root(gpu.DENSITY)},
        7,
        gpu.STEPS,
    )
    row = ids[1462, 10, 641:978].copy()
    if slots[len(row)].pop()[2] != OVERLAP or hashlib.sha256(row).hexdigest() != REPAIR:
        raise ValueError("expected the pinned loss-bank replacement")
    return row


class Diversity:
    """Shortlist similar documents by low shingle fingerprints; verify set similarity."""

    def __init__(self):
        self.bands = defaultdict(list)
        self.freq = Counter()
        self.total = 0
        self.seen = set()

    def reject(self, words):
        raw = " ".join(words).encode()
        key = hashlib.sha256(raw).digest()
        if key in self.seen:
            return "duplicate"
        shingles = {zlib.crc32(" ".join(words[i : i + 5]).encode()) for i in range(len(words) - 4)}
        if len(shingles) < 0.80 * (len(words) - 4) or len(shingles) < 12:
            return "internal_repeat"
        sample = sorted(shingles)[:12]
        bands = list(zip(sample[::2], sample[1::2], strict=True))
        for band in bands:
            for encoded in self.bands.get(band, ()):
                other = set(encoded)
                if 10 * len(shingles & other) >= 7 * len(shingles | other):
                    return "similar"
        grams = word_grams(words)
        # Reject records dominated by already frequent phrasing. Report the
        # actual final frequency distribution too, not just the admission rule.
        if sum(self.freq[g] > 15 for g in grams) * 100 > len(grams) * 15:
            return "boilerplate"
        self.seen.add(key)
        compact = array("I", shingles)
        for band in bands:
            self.bands[band].append(compact)
        self.freq.update(grams)
        self.total += len(grams)
        return None

    def report(self):
        limit = 15
        return {
            "documents": len(self.seen),
            "word8_document_hits": self.total,
            "distinct_word8": len(self.freq),
            "peak_word8": max(self.freq.values()),
            "word8_above_15": sum(v > limit for v in self.freq.values()),
            "hits_above_15": sum(v for v in self.freq.values() if v > limit),
        }


def lessons(module, seed):
    # Independent randomness for the change type and narrative details.
    change = random.Random(seed)
    rng = random.Random(seed + 1)
    for i in range(81920):
        flip = change.randrange(4) != 0
        family, text, first, second = module.generate(rng, i, flip)
        if (
            not family
            or not first
            or not second
            or first not in text
            or second not in text
            or (first != second) != flip
        ):
            raise ValueError(f"invalid worked example at {module.__name__}:{i}")
        yield family, text, i, flip


def word_grams(words):
    return {" ".join(words[i : i + 8]) for i in range(len(words) - 7)}


def probes(module, seed):
    # Fresh seeds and withheld scenarios. Never use scores to select data.
    taken = Counter()
    rng = random.Random(seed + 10000)
    for i in range(10000):
        flip = bool(i % 2)
        family, text, a, b = module.generate(rng, i, flip)
        if taken[family, flip] < 32:
            taken[family, flip] += 1
            yield family, text, a, b


def choose(cache, slots, edits, old, held, diversity, module, seed):
    tokenizer = parent.d.tokenizer
    rejected, counts, flips, volume = Counter(), Counter(), Counter(), Counter()
    digest = hashlib.sha256()
    total, placed = 0, 0
    withheld = {hashlib.sha256(text.encode()).digest() for _, text, _, _ in probes(module, seed)}
    for batch in batched(lessons(module, seed), 512):
        candidates = []
        for family, text, index, flip in batch:
            if family in HELD_OUT or volume[family] >= FAMILY_LIMIT:
                continue
            words = WORD.findall(text.lower())
            grams = word_grams(words)
            common = sum(diversity.freq[g] > 15 for g in grams)
            if common * 100 > 15 * len(grams):
                rejected["boilerplate"] += 1
                continue
            candidates.append((common / len(grams), index, family, text, flip, words))
        candidates.sort()
        if not candidates:
            continue
        values = tokenizer.encode(
            [x[3] for x in candidates], add_bos=True, add_eos=True, num_threads=6
        )
        for (_, index, family, text, flip, words), tokens in zip(candidates, values, strict=True):
            # Within each family, admit three changed outcomes per invariant.
            if flip != (counts[family] % 4 != 3):
                rejected["balance"] += 1
                continue
            n = len(tokens)
            if not 150 <= n <= 1024 or min(tokens[1:-1]) < 3 or max(tokens) >= gpu.VOCAB:
                rejected["encoding"] += 1
                continue
            if not slots[n] or volume[family] + n > FAMILY_LIMIT:
                rejected["length"] += 1
                continue
            ids = np.asarray(tokens, dtype="<u2")
            if (
                hashlib.sha256(text.encode()).digest() in withheld
                or held(text)
                or not old.isdisjoint(phrases(ids[1:-1], 10))
            ):
                rejected["overlap"] += 1
                continue
            issue = diversity.reject(words)
            if issue:
                rejected[issue] += 1
                continue
            key = slots[n].pop()[2]
            if key in edits:
                raise ValueError("repeated slot")
            edits[key] = ids
            digest.update(
                f"{family}:{index}:{int(flip)}:".encode() + key + hashlib.sha256(ids).digest()
            )
            counts[family] += 1
            volume[family] += n
            flips[family] += flip
            placed += 1
            total += n
        if batch[-1][2] % 20480 == 20479:
            print(module.__name__, batch[-1][2], total, dict(counts), flush=True)
    print(module.__name__, total, dict(counts), dict(flips), dict(rejected), flush=True)
    if (
        len(counts) != {"hinge_numbers": 5, "hinge_causes": 4}[module.__name__]
        or not 0.74 <= sum(flips.values()) / placed <= 0.76
    ):
        raise ValueError("incomplete or unbalanced curriculum")
    return {
        "targets": total,
        "records": placed,
        "families": dict(counts),
        "changed": dict(flips),
        "family_tokens": dict(volume),
        "rejected": dict(rejected),
        "seed": seed,
        "selection_sha256": digest.hexdigest(),
        "generator_sha256": hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest(),
    }


def select(cache):
    import hinge_causes
    import hinge_numbers

    if not __debug__:
        raise RuntimeError("solver assertions must be enabled")
    slots = destinations(cache)
    corrected = repair(cache, slots)
    edits = {OVERLAP: corrected}
    held = parent.exclusions(cache)
    old = index_parent(cache)
    path = reading.checked(cache / "boundary1b/build" / gpu.BOUNDARY / "heldout.u16", BANK)
    for row in np.fromfile(path, dtype="<u2").reshape(24, 1025):
        old.update(phrases(row, 10))
    diversity = Diversity()
    sources = {}
    for j, module in enumerate([hinge_numbers, hinge_causes]):
        sources[module.__name__] = choose(
            cache, slots, edits, old, held, diversity, module, SEED + 10 * j
        )
    info = {
        "sources": sources,
        "slots": len(edits),
        "exchange_sha256": reason.exchange_digest(edits.items()),
        "diversity": diversity.report(),
        "repair_sha256": REPAIR,
        "records": {"repair": 1, **{k: v["records"] for k, v in sources.items()}},
        "targets": {"repair": len(corrected), **{k: v["targets"] for k, v in sources.items()}},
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

    out = cache / "hinge1b/build"
    out.mkdir(mode=0o700)
    run = reading.rank_files(
        out / NAME, cache / "boundary1b/build" / gpu.BOUNDARY, rank, compressed=True
    )
    control = parent.CONTROL["run"]
    if edits or any(run[k] != control[k] for k in ("targets", "marked", "distinct_windows")):
        raise ValueError("incomplete exchange")
    report = dict(
        format="mindseed/hinge-v1",
        previous=control["sha256"],
        run=run,
        changed_tokens=changed,
        **info,
    )
    pin = DATA / "hinge1b/inputs.json"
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
