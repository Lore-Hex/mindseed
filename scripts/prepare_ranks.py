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


def comparison_batches(source, textbooks, overlay):
    from types import SimpleNamespace

    import bench_reader

    targets, _ = bench_reader.recipe(textbooks, overlay)
    args = SimpleNamespace(base=source, textbooks=textbooks, overlay=overlay)
    streams = bench_reader.open_streams(args, targets)
    _, plan = bench_reader.schedule(targets, gpu.ROWS * gpu.GPUS)
    ids, counts = bench_reader.partition(plan, streams, 0, 1)
    # Match the reference stage() padding even though these labels are masked.
    partial = (counts > 0) & (counts < gpu.LENGTH)
    for i, j in zip(*partial.nonzero(), strict=True):
        n = counts[i, j]
        ids[i, j, n+1:] = ids[i, j, n]
    return ids, counts


def prepare(source, dest, manifest, *, textbooks=None, overlay=None, extract=None,
            grounded=False, span=False, early=False):
    if early and not span:
        raise ValueError("--early requires --span")
    if (grounded or span) and (not extract or (grounded and span)):
        raise ValueError("choose one reading variant with its own overlay")
    if extract and (not textbooks or overlay or manifest["root"] != mix.MS50_ROOT):
        raise ValueError("Extract requires Books and its own reading overlay")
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
        if extract:
            import prepare_extract

            mix.verify(source, manifest)
            name = "span" if span else "grounded" if grounded else "extract"
            root = gpu.public_root("span-early" if early else name)
            ids, counts = prepare_extract.batches(source, textbooks, extract, gpu.ROWS * gpu.GPUS,
                                                  grounded=grounded, span=span, early=early)
        elif textbooks or overlay:
            mix.verify(source, manifest)
            name = "books-reader" if textbooks and overlay else "books" if textbooks else "reader"
            root = gpu.public_root(name)
            ids, counts = comparison_batches(source, textbooks, overlay)
        else:
            root = manifest["root"]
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
        if pack.digest(checks) != gpu.RANK_PINS.get(root):
            raise ValueError("rank data differs from original loader")
        pack.atomic(scratch / "ranks.json", checks)
        scratch.rename(dest)
        return root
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
    p.add_argument("--textbooks", type=Path, help="use the pinned Classroom textbook and Khan streams")
    p.add_argument("--overlay", type=Path, help="use the pinned late SQuAD training windows")
    p.add_argument("--extract", type=Path, help="use the progressive answer-weighted overlay")
    variant = p.add_mutually_exclusive_group()
    variant.add_argument("--grounded", action="store_true", help="use Grounded ranks for both refusal weights")
    variant.add_argument("--span", action="store_true", help="use the pinned follow-up and span-start ranks")
    p.add_argument("--early", action="store_true", help="start Span halfway through training")
    p.add_argument("--compare", action="store_true", help="also time original serial staging")
    args = p.parse_args()
    if (args.textbooks or args.overlay or args.extract) and (args.classroom or args.compare):
        p.error("Reader variants have no Classroom or unpartitioned loader")
    m = (gpu.classroom_manifest(args.source) if args.classroom
         else mix.load(args.source, mix.MS50_ROOT))
    start = time.monotonic()
    root = prepare(args.source, args.dest, m, textbooks=args.textbooks, overlay=args.overlay,
                   extract=args.extract, grounded=args.grounded, span=args.span, early=args.early)
    m = {**m, "root": root}
    report = {"root": m["root"], "targets": gpu.BUDGET,
              "prepare_seconds": time.monotonic() - start,
              "cached_serial_seconds": measure(args.dest, m, gpu.stage_cached)}
    if args.compare:
        report["original_serial_seconds"] = measure(args.source, m, gpu.stage)
    print(json.dumps(report))
