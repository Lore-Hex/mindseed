# SPDX-License-Identifier: Apache-2.0
"""Read back exactly what the eight public workers consume, with no GPU or weights."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_8gpu as gpu


def check(folder):
    seen = set()
    batches = np.zeros((2, gpu.STEPS), np.int64)
    repeats = 0
    root = gpu.public_root(gpu.CORRECTIONS)
    for rank in range(gpu.GPUS):
        ids, n = gpu.stage_cached(folder, {"root": root}, rank, 2 * gpu.STEPS)
        if not (
            ids.min() >= 0 and ids.max() < gpu.VOCAB and n.min() >= 0 and n.max() <= gpu.LENGTH
        ):
            raise ValueError("invalid token or count")
        batches += n.sum(axis=1).reshape(2, -1)
        for row, count in zip(ids.reshape(-1, gpu.LENGTH + 1), n.ravel(), strict=True):
            if not count:
                continue
            digest = hashlib.sha256(row[1 : count + 1]).digest()
            repeats += int(digest in seen)
            seen.add(digest)
    expected = np.minimum(gpu.GLOBAL_BATCH, gpu.BUDGET - np.arange(gpu.STEPS) * gpu.GLOBAL_BATCH)
    if not np.all(batches == expected):
        raise ValueError("incorrect distributed counts")
    if repeats:
        raise ValueError(f"{repeats} duplicate training windows")
    return {
        "root": root,
        "half_targets": batches.sum(axis=1).tolist(),
        "distinct_windows": len(seen),
        "repeated_windows": repeats,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ranks", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    summary = check(args.ranks)
    with args.report.open("x") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    print(summary)
