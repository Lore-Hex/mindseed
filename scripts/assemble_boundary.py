# SPDX-License-Identifier: Apache-2.0
"""Boundary: move Anchor's refusal bonuses to longer answers without repacking."""

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from itertools import islice
from pathlib import Path

import numpy as np
import sentencepiece as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import assemble_anchor as anchor
import bench_8gpu as gpu
from distill500 import pack, reading
from reader_exam import squad_tokens
from relay_reader import MARK, read_frames

RECIPE = "format-boundary1b"


def plan(folder):
    spec = json.loads((anchor.anchor_sources.MANIFEST.parent / "inputs.json").read_bytes())
    path = reading.checked(folder / "anchor.u16", spec["sha256"])
    vocab = reading.checked(
        folder / anchor.RECIPE / "tokenizer.model", anchor.base.published.VOCAB_PIN
    )
    tok = sp.SentencePieceProcessor(model_file=str(vocab))
    refusal = tok.encode("Not stated.", add_eos=True)
    if len(refusal) != 4:
        raise ValueError("unexpected refusal width")
    rows = read_frames(np.memmap(path, dtype="<u2", mode="r"))
    for _ in islice(rows, sum(x["records"] for x in spec["retained"].values())):
        pass

    # Match entire framed records in the pinned ranks, not a label substring
    # which could also occur in an unrelated article or question.
    edits, candidates = {}, []
    stats = {}
    for name in anchor.SPANS:
        meta = spec["spans"][name]
        count = Counter()
        stats[name] = count
        suffix = tok.encode("\nA:" if name == "faq" else "\nAnswer:")[1:]
        for i in range(meta["records"]):
            row = next(rows)
            if name == "select":
                continue
            negative = name not in ("syn", "adv") and i % 2
            key = hashlib.sha256(row).digest()
            if negative:
                if (row[-4:] % MARK).tolist() != refusal:
                    raise ValueError("not a refusal")
                if row[-1] >= MARK:
                    count["marked_refusals"] += 1
                    keep_every = 2 if name in ("link", "end") else 8
                    if key[0] % keep_every:
                        edits[key] = (-4, -3, -2, -1)
                        count["reduced"] += 1
                continue
            if row[-1] >= MARK:
                continue
            # The prompt and label were encoded separately. Only consider
            # full answer labels of 3+ normalized words, including their EOS.
            tail = row[-(16 + len(suffix)) :].tolist()
            ends = [j for j in range(len(suffix), len(tail)) if tail[j - len(suffix) : j] == suffix]
            if len(ends) != 1 or not 4 <= (n := len(tail) - ends[0]) <= 16:
                continue
            label = tail[-n:]
            if max(label) >= MARK or label[-1] != 2:
                raise ValueError("bad answer label")
            if len(squad_tokens(tok.decode(label[:-1]))) >= 3:
                candidates.append((key, name, n))
                count["eligible"] += 1
    reduced = sum(c["reduced"] for c in stats.values())
    if not 0 < reduced <= len(candidates):
        raise ValueError("too few long answers")
    # One four-target refusal pays for the start, continuation, final
    # content token and stopping point of one previously unweighted span.
    for key, name, n in sorted(candidates)[:reduced]:
        edits[key] = (-n, 1 - n, -2, -1)
        stats[name]["boosted"] += 1
    if len(edits) != 2 * reduced:
        raise ValueError("repeated records")
    return edits, stats, spec


def apply(ids, valid, edits):
    block = ids[:, :, 1:].copy()
    flat = block.ravel()
    starts = np.flatnonzero(flat == 1)
    stops = np.flatnonzero((flat == 2) | (flat == MARK + 2))
    n = np.searchsorted(stops, starts)
    width = block.shape[-1]
    for start, j in zip(starts, n, strict=True):
        if j == len(stops) or stops[j] // width != start // width:
            continue
        stop = stops[j] + 1
        row = flat[start:stop]
        positions = edits.pop(hashlib.sha256(row).digest(), None)
        if positions:
            if stop - 1 >= start // width * width + valid.flat[start // width]:
                raise ValueError("update in padding")
            row[list(positions)] ^= MARK
    if not np.array_equal(block % MARK, ids[:, :, 1:] % MARK):
        raise ValueError("token drift")
    ids[:, :, 1:] = block


def build(cache):
    source = cache / "anchor1b/build"
    parent = source / anchor.RECIPE
    edits, stats, spec = plan(source)
    print("planned", len(edits), stats, flush=True)
    out = cache / "boundary1b/build"
    out.mkdir(parents=True, mode=0o700)
    dest = out / RECIPE

    def rank(i):
        ids, counts = gpu.stage_cached(parent, {"root": gpu.public_root(gpu.ANCHOR)}, i, gpu.STEPS)
        apply(ids, counts, edits)
        print("rank", i, "remaining", len(edits), flush=True)
        return ids, counts

    run = reading.rank_files(dest, parent, rank)
    if edits or any(run[k] != spec["run"][k] for k in ("targets", "marked", "distinct_windows")):
        raise ValueError("incomplete exchange")
    for i in range(gpu.GPUS):
        path = dest / f"rank-{i}.bin"
        with pack.zstd.open(path.with_suffix(".bin.zst"), "xb", level=2) as f:
            f.write(path.read_bytes())
    info = {
        "format": "mindseed/boundary-v1",
        "previous": gpu.PUBLIC_RANKS[gpu.ANCHOR],
        "sections": stats,
        "run": run,
    }
    pack.atomic(out / "inputs.json", pack.canonical(info))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    build(parser.parse_args().cache)
