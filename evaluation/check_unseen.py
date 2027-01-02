# SPDX-License-Identifier: Apache-2.0
"""Detect exact in-context 32-token overlap anywhere in the new prompts."""

import argparse
import sys
from pathlib import Path

import numpy as np
import sentencepiece as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_unseen import exam, pack, s


def fingerprints(windows):
    # Only a filter: verify the full 32 tokens for each candidate.
    value = np.zeros(windows.shape[:-1], dtype=np.uint32)
    for i in (0, 4, 8, 12, 16):
        value *= 8191
        value += windows[..., i]
    return value & 0xFFFFFF


def index(prompts):
    lookup = set()
    snippets = {}
    for name, ids in prompts.items():
        if len(ids) < 32:
            raise ValueError("short prompt")
        a = np.asarray(ids, dtype="<u2")
        for i in range(len(a) - 31):
            snippets.setdefault(a[i : i + 32].tobytes(), set()).add(name)
        for i in range(len(a) - 16):
            lookup.add(a[i : i + 17].tobytes())
    # Every run of 32 matching tokens contains a 17-token run whose
    # training offset is divisible by 16, even at the end of a window.
    table = np.zeros(1 << 24, dtype=bool)
    words = np.frombuffer(b"".join(lookup), dtype="<u2").reshape(-1, 17)
    table[fingerprints(words)] = True
    return table, lookup, snippets


def scan(rows, filters):
    table, lookup, snippets = filters
    windows = np.lib.stride_tricks.sliding_window_view(rows, 17, axis=-1)[:, ::16]
    hits = set()
    for row, block in zip(*np.nonzero(table[fingerprints(windows)]), strict=True):
        if windows[row, block].tobytes() not in lookup:
            continue
        k = int(block) * 16
        for i in range(max(0, k - 15), min(k + 1, rows.shape[1] - 31)):
            hits.update(snippets.get(rows[row, i : i + 32].tobytes(), ()))
    return hits


def check(folder, seed, *, make_exam=exam):
    recipe = folder.name
    tok = sp.SentencePieceProcessor(model_file=str(folder / "tokenizer.model"))
    data = {
        f"{i}-{side}": tok.encode(r[side]) for i, r in enumerate(make_exam(seed)) for side in "ab"
    }
    filters = index(data)
    hits = set()
    count = 0
    for rank in range(s.gpu.GPUS):
        ids, counts = s.gpu.stage_cached(
            folder, {"root": s.gpu.public_root(recipe)}, rank, s.gpu.STEPS
        )
        count += int(counts.sum())
        for start in range(0, s.gpu.STEPS, 256):
            block = ids[start : start + 256, :, 1:].astype("<u2") % s.gpu.VOCAB
            block[np.arange(s.gpu.LENGTH) >= counts[start : start + 256, :, None]] = s.gpu.VOCAB
            hits.update(scan(block.reshape(-1, s.gpu.LENGTH), filters))
        del ids
    if count != s.gpu.BUDGET:
        raise ValueError("incomplete training stream")
    return {"seed": seed, "recipe": recipe, "targets": count, "matching_prompts": sorted(hits)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int)
    p.add_argument("out", type=Path)
    p.add_argument("folders", nargs="+", type=Path)
    args = p.parse_args()
    results = []
    for folder in args.folders:
        result = check(folder, args.seed)
        print(result, flush=True)
        results.append(result)
    with args.out.open("xb") as f:
        f.write(pack.canonical(results))
