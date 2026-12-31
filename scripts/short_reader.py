# SPDX-License-Identifier: Apache-2.0
"""One-seventh budget: complete lessons, prose with matched QA, and a random control."""

import argparse
import bisect
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_8gpu as gpu
import reading_billion as reading

from mindseed import pack

DENSE = Path(__file__).resolve().parents[1] / "data/published-billion/dense-candidate.json"
N = gpu.GPUS * gpu.ROWS


def bins(stream):
    """Fit longest remaining records first. Never split an answer or lesson."""
    by_length = defaultdict(list)
    cursor = 0
    while cursor < len(stream):
        n = int(stream[cursor])
        row = stream[cursor + 1 : cursor + n + 1]
        if (
            not 2 <= n <= gpu.LENGTH
            or len(row) != n
            or row[0] != 1
            or row[-1] not in (2, 2 + gpu.VOCAB)
            or row.max() >= 2 * gpu.VOCAB
        ):
            raise ValueError("invalid dense record")
        by_length[n].append(row)
        cursor += 1 + n
    sizes = sorted(by_length)
    rng = random.Random(31415)
    while sizes:
        room = gpu.LENGTH
        batch = []
        while i := bisect.bisect_right(sizes, room):
            n = sizes[i - 1]
            batch.append(by_length[n].pop())
            if not by_length[n]:
                sizes.pop(i - 1)
            room -= n
        rng.shuffle(batch)
        yield batch


def paired(records, background):
    # Keep all QA spans fixed. Swap only lesson text for contiguous Cosmopedia tokens.
    shape = (gpu.SHORT_STEPS * N, gpu.LENGTH + 1)
    dense = np.zeros(shape, dtype="<u2")
    prose = np.zeros_like(dense)
    counts = np.zeros(shape[0], dtype="<i4")
    slots = np.random.default_rng(1729).permutation(len(counts))
    cursor = 0
    for slot, group in enumerate(bins(records)):
        i = slots[slot]
        dense[i, 0] = prose[i, 0] = 2
        start = 1
        for doc in group:
            end = start + len(doc)
            dense[i, start:end] = doc
            if doc[-1] == 2:
                prose[i, start:end] = background[cursor : cursor + len(doc)]
                cursor += len(doc)
            else:
                prose[i, start:end] = doc
            start = end
        counts[i] = start - 1
    if cursor != 96_230_104 or counts.sum() != gpu.SHORT_BUDGET:
        raise ValueError("wrong dense budget")
    return dense, prose, counts


def random_windows(restarts, counts):
    # The original 1B control was the first half of the pinned 2B stream.
    # Sample full windows without replacement; apply exactly the same padding mask.
    per_rank = gpu.STEPS * gpu.ROWS
    selected = np.random.default_rng(2718).choice(
        (gpu.BUDGET // gpu.LENGTH), size=len(counts), replace=False
    )
    step, rem = divmod(selected, N)
    rank, row = divmod(rem, gpu.ROWS)
    out = np.zeros((len(counts), gpu.LENGTH + 1), dtype="<u2")
    root = {"root": gpu.public_root(gpu.RESTARTS)}
    for i in range(gpu.GPUS):
        ids, valid = gpu.stage_cached(restarts, root, i, gpu.STEPS)
        where = np.flatnonzero((rank == i) & (counts > 0))
        offsets = step[where] * gpu.ROWS + row[where]
        if not np.all(valid.ravel()[offsets] == gpu.LENGTH):
            raise ValueError("sample includes incomplete control window")
        batch = ids.reshape(per_rank, -1)[offsets]
        batch[np.arange(gpu.LENGTH + 1) > counts[where, None]] = 0
        out[where] = batch
        del ids, valid
    return out


def build(args):
    meta = json.loads(DENSE.read_bytes())
    stream = np.memmap(
        reading.checked(args.dense / "records.u16", meta["sha256"]), mode="r", dtype="<u2"
    )
    background = np.memmap(
        reading.checked(args.text / "cosmopedia-v2.u16", reading.COSMO), mode="r", dtype="<u2"
    )
    dense, prose, counts = paired(stream, background)
    valid = counts.reshape(gpu.SHORT_STEPS, gpu.GPUS, gpu.ROWS)
    expected = valid.sum(axis=(1, 2))
    if not np.all((expected > 0) & (expected <= gpu.GLOBAL_BATCH)):
        raise ValueError("invalid batch counts")
    report = {"counts_sha256": pack.digest(pack.canonical(expected.tolist())), "runs": []}
    previous = None
    for name, data in zip(
        gpu.SHORT_RUNS, (dense, prose, random_windows(args.restarts, counts)), strict=True
    ):
        rows = data.reshape(*valid.shape, gpu.LENGTH + 1)
        dest = args.out / name
        result = reading.rank_files(
            dest, args.restarts, lambda i, rows=rows: (rows[:, i], valid[:, i]), expected=expected
        )
        report["runs"].append(result)
        for rank in range(gpu.GPUS):
            path = dest / f"rank-{rank}.bin"
            delta = np.fromfile(path, "u1")
            if previous:
                delta ^= np.memmap(previous / path.name, mode="r", dtype="u1")
            with pack.zstd.open(path.with_suffix(".bin.zst"), "xb", level=2) as f:
                f.write(delta)
        previous = dest
    print(report["counts_sha256"])
    pack.atomic(args.out / "inputs.json", pack.canonical(report))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("dense", "text", "restarts", "out"):
        cli.add_argument(field, type=Path)
    build(cli.parse_args())
