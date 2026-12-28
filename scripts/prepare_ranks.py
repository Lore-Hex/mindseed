# SPDX-License-Identifier: Apache-2.0
"""Prepare a pinned public MS-50M rank cache locally before starting the GPU clock."""
import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_8gpu as gpu

from mindseed import mix, pack


def prepare(source, dest, manifest):
    if dest.exists() or dest.resolve().is_relative_to(source.resolve()):
        raise ValueError("choose a new rank cache outside the source")
    dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(dir=dest.parent))
    try:
        for filename, key in (("tokenizer.model", "vocab_sha256"),
                              ("heldout.u16", "heldout_sha256")):
            content = pack.limited(source / filename, 1024**2)
            if pack.digest(content) != manifest[key]:
                raise ValueError(f"integrity failure: {filename}")
            pack.atomic(scratch / filename, content)
        pack.atomic(scratch / "mix.json", pack.canonical(manifest))
        # Reconstruct each complete global batch once, then cut it by worker.
        ids, counts = gpu.stage(source, manifest, 0, gpu.STEPS,
                                rows=gpu.ROWS * gpu.GPUS, length=gpu.LENGTH, world=1)
        hashes = []
        for rank in range(gpu.GPUS):
            part = slice(rank * gpu.ROWS, (rank + 1) * gpu.ROWS)
            h = hashlib.sha256()
            with (scratch / f"rank-{rank}.bin").open("xb") as out:
                Path(out.name).chmod(0o600)
                for array, kind in ((counts, "<i4"), (ids, "<i2")):
                    block = memoryview(array[:, part].astype(kind, order="C", copy=False))
                    h.update(block)
                    out.write(block)
                    del block
            hashes.append(h.hexdigest())
        checks = pack.canonical(hashes)
        if pack.digest(checks) != gpu.RANK_PINS.get(manifest["root"]):
            raise ValueError("rank data differs from original loader")
        pack.atomic(scratch / "ranks.json", checks)
        scratch.rename(dest)
    finally:
        if scratch.exists():
            shutil.rmtree(scratch)


def measure(folder, manifest, loader):
    start = time.monotonic()
    total = 0
    for rank in range(gpu.GPUS):
        ids, counts = loader(folder, manifest, rank, gpu.STEPS)
        total += int(counts.sum())
        del ids, counts
    if total != gpu.BUDGET:
        raise ValueError("wrong training budget")
    return time.monotonic() - start


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--classroom", action="store_true")
    p.add_argument("--compare", action="store_true", help="also time original serial staging")
    args = p.parse_args()
    m = (gpu.classroom_manifest(args.source) if args.classroom
         else mix.load(args.source, mix.MS50_ROOT))
    start = time.monotonic()
    prepare(args.source, args.dest, m)
    report = {"root": m["root"], "targets": gpu.BUDGET,
              "prepare_seconds": time.monotonic() - start,
              "cached_serial_seconds": measure(args.dest, m, gpu.stage_cached)}
    if args.compare:
        report["original_serial_seconds"] = measure(args.source, m, gpu.stage)
    print(json.dumps(report))
