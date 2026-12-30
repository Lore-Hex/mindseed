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


def check(folder, recipe=gpu.CORRECTIONS):
    seen = set()
    batches = np.zeros((2, gpu.STEPS), np.int64)
    repeats = 0
    root = gpu.public_root(recipe)
    marked = recipe in gpu.WEIGHTED_WSP
    stops = [0, 0]
    if recipe == gpu.RESTARTS:
        import train_wsp50 as sft

        tok = sft.tokenizer(folder / "tokenizer.model")
        prompt = tok.encode(sft.observation([0] * 8), add_bos=True)
        action = tok.encode("0 0 stop", add_eos=True)
        terminal = np.asarray(prompt + [x + gpu.VOCAB for x in action], "<u2").tobytes()
    weighted = 0
    for rank in range(gpu.GPUS):
        ids, n = gpu.stage_cached(folder, {"root": root}, rank, 2 * gpu.STEPS)
        if not (
            ids.min() >= 0
            and ids.max() < gpu.VOCAB * (2 if marked else 1)
            and n.min() >= 0
            and n.max() <= gpu.LENGTH
        ):
            raise ValueError("invalid token or count")
        batches += n.sum(axis=1).reshape(2, -1)
        if marked:
            weighted += int(np.count_nonzero(ids[:, :, 1:] >= gpu.VOCAB))
            if recipe == gpu.RESTARTS:
                for half, data in enumerate(np.split(ids, 2)):
                    stops[half] += data[:, :, 1:].tobytes().count(terminal)
            ids %= gpu.VOCAB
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
    if marked:
        expected_weighted = sum(
            row["weighted"]
            for source in ("reading", "editing", "direct")
            for row in json.loads((folder / (source + ".json")).read_bytes()).values()
        )
        if not weighted or weighted != expected_weighted:
            raise ValueError("incorrect answer marker count")
    if recipe == gpu.RESTARTS:
        probes = json.loads((folder / "editing.json").read_bytes())["probes"]
        if sum(stops) != probes["stops"] or min(stops) < (probes["writes"] + sum(stops)) // 20:
            raise ValueError("missing terminal supervision")
    return {
        **({"marked_stops_per_half": stops} if recipe == gpu.RESTARTS else {}),
        **({"weighted": weighted} if marked else {}),
        "root": root,
        "half_targets": batches.sum(axis=1).tolist(),
        "distinct_windows": len(seen),
        "repeated_windows": repeats,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ranks", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--recipe", choices=sorted(gpu.WIDE_RECIPES), default=gpu.CORRECTIONS)
    args = parser.parse_args()
    summary = check(args.ranks, args.recipe)
    with args.report.open("x") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    print(summary)
