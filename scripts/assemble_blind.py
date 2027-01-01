# SPDX-License-Identifier: Apache-2.0
"""Pack blind curriculum 01. Never split the two variants into the same context."""

import argparse
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_8gpu as gpu
import prepare_blind as bank
import screen_blind as prose
from reading_billion import local, pack, rank_files

WIDTH = gpu.LENGTH
RECIPE = "format-blind1b"


def select_prose(root):
    folder = root / "prose"
    files = [folder / f"{i:02}.idx" for i in range(len(prose.fetch.entries()))]
    tables = [np.fromfile(p, dtype=prose.INDEX) for p in files]
    data = [np.memmap(p.with_suffix(".u16"), dtype="<u2", mode="r") for p in files]
    parts = np.repeat(np.arange(len(files)), [len(t) for t in tables])
    table = np.concatenate(tables)
    ranked = np.argsort(-table["score"], kind="stable")
    used, docs = set(), []
    budget = sum(bank.PLAN["prose"]) * bank.M
    n = 0
    for i in ranked:
        value, offset, size, opening, doc = table[i].tolist()
        if opening in used or doc in used:
            continue
        used.update((opening, doc))
        docs.append((parts[i], offset, size))
        n += size
        if n >= budget:
            break
    if n < budget:
        raise ValueError(f"not enough distinct prose: {n}")
    random.Random(8732).shuffle(docs)
    path = root / "selected.u16"
    with path.open("xb") as out:
        for i, start, size in docs:
            out.write(data[i][start : start + size])
        out.truncate(2 * budget)
    result = {
        "selected": len(docs),
        "candidates": len(table),
        "minimum_score": value,
        "tail_tokens_removed": n - budget,
        "sha256": local.file_hash(path),
    }
    pack.atomic(root / "selected.json", pack.canonical(result))
    print(result, flush=True)


def exact_tail(lengths, needed):
    # Bit k records whether some subset totals k. Reconstruct a solution
    # backwards, using each complete pair at most once.
    states = [1]
    mask = (1 << (needed + 1)) - 1
    for i, n in enumerate(lengths):
        bits = states[-1]
        states.append((bits | (bits << int(n))) & mask)
        if states[-1] >> needed:
            result = []
            for j in range(i, -1, -1):
                if not (states[j] >> needed) & 1:
                    result.append(j)
                    needed -= int(lengths[j])
            return result[::-1]
    raise ValueError("no exact set of pairs")


def choose(folder, family, phase, seen):
    path = folder / f"{family}-{phase}.u16"
    table = np.fromfile(path.with_suffix(".idx"), dtype=bank.INDEX)
    data = np.memmap(path, dtype="<u2", mode="r")
    left = bank.PLAN[family][phase] * bank.M
    tail, chosen = [], []
    for key, a, b, start, n, m in table.tolist():
        if key in seen or a in seen or b in seen:
            continue
        seen.update((key, a, b))
        if left > 8192:
            left -= n + m
            chosen.append((start, n, m))
        else:
            tail.append((start, n, m))
            if len(tail) == 256:
                break
    if left > 8192:
        raise ValueError(f"{family} {phase}: short {left}")
    chosen.extend(tail[i] for i in exact_tail([n + m for _, n, m in tail], left))
    return data, chosen


def pack_side(records, buffers, output, row, rng):
    # Best fit by remaining width. Across a phase, A and B never share
    # rows. Fill unused tails with prose rather than truncated solutions.
    bins = defaultdict(list)
    widths = 0
    rng.shuffle(records)
    for source, start, n in records:
        fits = widths >> n
        if fits:
            remaining = n + (fits & -fits).bit_length() - 1
            pos = bins[remaining].pop()
            if not bins[remaining]:
                widths ^= 1 << remaining
        else:
            pos = row
            row += 1
            remaining = WIDTH
        col = WIDTH - remaining
        output[pos, col : col + n] = buffers[source][start : start + n]
        remaining -= n
        if remaining:
            bins[remaining].append(pos)
            widths |= 1 << remaining
    return row, bins


def phase_rows(root, phase, seen):
    counts = {k: v[phase] * bank.M for k, v in bank.PLAN.items()}
    total = sum(counts.values())
    nrows, partial = divmod(total, WIDTH)
    out = np.zeros((nrows + bool(partial), WIDTH), dtype="<u2")
    rng = random.Random(4310 + phase)
    info = {}
    buffers = {}
    sides = [[], []]
    for family, budget in counts.items():
        if family == "prose":
            continue
        buf, chosen = choose(root / "bank", family, phase, seen)
        buffers[family] = buf
        if sum(n + m for _, n, m in chosen) != budget:
            raise ValueError("bad budget")
        info[family] = len(chosen)
        for start, n, m in chosen:
            side = rng.randrange(2)
            sides[side].append((family, start, n))
            sides[1 - side].append((family, start + n, m))
    prose_offset = sum(bank.PLAN["prose"][:phase]) * bank.M
    stream = np.memmap(
        root / "selected.u16",
        mode="r",
        dtype="<u2",
        offset=prose_offset * 2,
        shape=(counts["prose"],),
    )
    p = row = 0
    for side in sides:
        row, bins = pack_side(side, buffers, out, row, rng)
        for width, indices in bins.items():
            for ix in indices:
                out[ix, -width:] = stream[p : p + width]
                p += width
        side.clear()
    if row > nrows or len(stream) - p != total - row * WIDTH:
        raise ValueError("not enough prose for complete synthetic contexts")
    out[row:].reshape(-1)[: len(stream) - p] = stream[p:]
    if out.max() >= gpu.VOCAB or not out.ravel()[:total].all():
        raise ValueError("marked, unknown or missing targets")
    np.random.default_rng(4091 + phase).shuffle(out[:nrows])
    print(phase, counts, info, "gap fill", p, flush=True)
    return out, {"targets": counts, "pairs": info, "tail_fill": p}


def assemble(cache):
    root = cache / "blind1b"
    dest = root / "build"
    dest.mkdir()
    selected = json.loads((root / "selected.json").read_bytes())
    if selected["sha256"] != local.file_hash(root / "selected.u16"):
        raise ValueError("different prose")
    original = cache / "ms-50m-1b"
    gpu.mix.verify(original, gpu.mix.load(original, gpu.mix.MS50_ROOT))
    ids = np.zeros((gpu.STEPS * gpu.GPUS * gpu.ROWS, WIDTH + 1), dtype="<u2")
    valid = np.clip(gpu.BUDGET - np.arange(len(ids)) * WIDTH, 0, WIDTH).astype("<i4")
    phases, seen = [], set()
    offset = 0
    for phase in range(3):
        rows, info = phase_rows(root, phase, seen)
        phases.append(info)
        ids[offset : offset + len(rows), 1:] = rows
        offset += len(rows)
        del rows
    if offset != np.count_nonzero(valid):
        raise ValueError("window count")
    ids[:offset, 0] = 2
    del seen

    def produce(i):
        return (
            ids.reshape(gpu.STEPS, gpu.GPUS, gpu.ROWS, -1)[:, i],
            valid.reshape(gpu.STEPS, gpu.GPUS, gpu.ROWS)[:, i],
        )

    path = dest / RECIPE
    run = rank_files(path, original, produce)
    if run["targets"] != 10**9 or run["marked"]:
        raise ValueError("expected ordinary causal loss on exactly 1B targets")
    info = {"format": "mindseed/blind-01", "prose": selected, "phases": phases, "run": run}
    pack.atomic(dest / "inputs.json", pack.canonical(info))
    for i in range(gpu.GPUS):
        src = path / f"rank-{i}.bin"
        with pack.zstd.open(src.with_suffix(".bin.zst"), "xb", level=4) as f:
            f.write(src.read_bytes())


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("action", choices=["select", "pack"])
    args = p.parse_args()
    if args.action == "select":
        select_prose(args.cache / "blind1b")
    else:
        assemble(args.cache)
