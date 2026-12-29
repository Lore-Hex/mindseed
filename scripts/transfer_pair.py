# SPDX-License-Identifier: Apache-2.0
"""Transport pinned public Format ranks plus the changed Reason rows, never weights."""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_8gpu as gpu

from mindseed import local, pack

if sys.version_info < (3, 14):
    from backports import zstd
else:
    from compression import zstd


def delta(first, second):
    if first.shape != second.shape or first.dtype != second.dtype:
        raise ValueError("incompatible ranks")
    changed = (first != second).any(axis=-1).reshape(-1)
    return np.flatnonzero(changed).astype("<u4"), second.reshape(len(changed), -1)[changed]


def restore(first, indices, changes):
    rows = first.reshape(-1, first.shape[-1])
    if (len(indices) != len(changes) or (len(indices) and indices[-1] >= len(rows))
            or (indices[1:] <= indices[:-1]).any()):
        raise ValueError("invalid substitution indices")
    rows[indices] = changes


def encode(folder, rank):
    def load(name):
        return gpu.stage_cached(folder / name, {"root": gpu.public_root(name)}, rank, gpu.STEPS)

    first, counts = load("format")
    second, other = load("reason")
    if not np.array_equal(counts, other):
        raise ValueError("target masks differ")
    indices, changes = delta(first, second)
    with zstd.open(folder / f"rank-{rank}.bin.zst", "xb", level=2) as out:
        for block in (counts, first, np.array([len(indices)], dtype="<u4"), indices, changes):
            out.write(memoryview(block).cast("B"))


def decode(folder, rank):
    names = ("format", "reason")
    paths = [folder / f"cache-{name}" for name in names]
    expected = []
    for name, path in zip(names, paths, strict=True):
        raw = pack.limited(path / "ranks.json", 1024)
        if pack.digest(raw) != gpu.PUBLIC_RANKS[name]:
            raise ValueError("unexpected destination rank manifest")
        expected.append(json.loads(raw)[rank])
    count = gpu.STEPS * gpu.ROWS
    width = gpu.LENGTH + 1
    with zstd.open(folder / f"rank-{rank}.bin.zst", "rb") as src:
        def read(size):
            block = src.read(size)
            if len(block) != size:
                raise ValueError("truncated rank transfer")
            return block

        counts = read(4 * count)
        ids = np.frombuffer(read(2 * count * width), dtype="<i2").copy().reshape(count, width)
        n = int.from_bytes(read(4), "little")
        if n > count:
            raise ValueError("too many substitutions")
        indices = np.frombuffer(read(n * 4), dtype="<u4")
        changes = np.frombuffer(read(n * width * 2), dtype="<i2").reshape(n, width)
        if src.read(1):
            raise ValueError("unexpected rank trailer")
    for i, path in enumerate(paths):
        if i:
            restore(ids, indices, changes)
        file = path / f"rank-{rank}.bin"
        with file.open("xb") as dest:
            dest.write(counts)
            dest.write(ids)
        if local.file_hash(file) != expected[i]:
            raise ValueError("reconstructed rank digest mismatch")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("encode", "decode"))
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = [pool.submit(encode if args.action == "encode" else decode, args.folder, rank)
                 for rank in range(gpu.GPUS)]
        for task in tasks:
            task.result()
