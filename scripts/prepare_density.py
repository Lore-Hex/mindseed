# SPDX-License-Identifier: Apache-2.0
"""Extract scored, benchmark-screened lessons from pinned public training shards."""

import argparse
import hashlib
import json
import os
import shutil
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import assemble_focus as parent
import density_lessons as lessons
import numpy as np
from fetch_density import INPUTS, verified

INDEX = np.dtype([("score", "<i4"), ("row", "<u4"), ("n", "<u2"), ("start", "<u8")])


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def selector():
    return [digest(Path(mod.__file__)) for mod in (lessons, lessons.clarity)]


def load(root, key):
    receipt = json.loads((root / f"{key}.json").read_bytes())
    if (
        receipt["source"] != INPUTS[key]["sha256"]
        or receipt["selector"] != selector()
        or any(digest(root / f"{key}.{suffix}") != receipt[suffix] for suffix in ("idx", "u16"))
    ):
        raise ValueError("stale density candidates: " + key)
    return receipt


def screen(cache, key, source=None):
    import pyarrow.parquet as pq

    folder = cache / "density1b"
    root = folder / "screen"
    src = pq.ParquetFile(verified(source or folder, key))
    if (root / f"{key}.json").exists():
        return load(root, key)
    held = parent.exclusions(cache)
    dialogue = key.startswith("magpie")
    column = "messages" if dialogue else "text"
    extract = lessons.dialogue if dialogue else lessons.textbook
    rows, kept, total = 0, 0, 0
    rejected = Counter()
    version = selector()
    with (root / f"{key}.idx").open("wb") as idx, (root / f"{key}.u16").open("wb") as buf:
        for batch in src.iter_batches(batch_size=512, columns=[column]):
            work = []
            for record in batch.column(0).to_pylist():
                best = extract(record)
                if not best:
                    rejected["no_lesson"] += 1
                work.extend((rows, score, text) for score, text in best[:2])
                rows += 1
            if not work:
                continue
            values = parent.d.tokenizer.encode(
                [w[2] for w in work], add_bos=True, add_eos=True, num_threads=1
            )
            index = []
            for (row, score, text), ids in zip(work, values, strict=True):
                if not 80 <= len(ids) <= 1024 or min(ids[1:-1]) < 3 or max(ids) >= parent.gpu.VOCAB:
                    rejected["encoding"] += 1
                elif held(text):
                    rejected["protected"] += 1
                else:
                    index.append((score, row, len(ids), total))
                    buf.write(np.asarray(ids, dtype="<u2").tobytes())
                    total += len(ids)
                    kept += 1
            idx.write(np.asarray(index, dtype=INDEX).tobytes())
    if rows != src.metadata.num_rows or version != selector():
        raise ValueError("incomplete screening or selector changed during extraction")
    info = {
        "source": INPUTS[key]["sha256"],
        "selector": version,
        "rows": rows,
        "candidates": kept,
        "tokens": total,
        "rejected": dict(rejected),
        "idx": digest(root / f"{key}.idx"),
        "u16": digest(root / f"{key}.u16"),
    }
    parent.pack.atomic(root / f"{key}.json", parent.pack.canonical(info))
    return info


def stream(cache, key):
    """Use bounded scratch space instead of retaining the raw source cache."""
    from fetch_density import fetch, metadata

    folder = cache / "density1b"
    root = folder / "screen"
    if (root / f"{key}.json").exists():
        return load(root, key)
    base, row = metadata(key)
    if shutil.disk_usage(folder).free < row["bytes"] + 4 * 1024**3:
        raise ValueError("insufficient scratch space")
    tmp = folder / "scratch"
    tmp.mkdir(mode=0o700, exist_ok=True)
    path = fetch(tmp, row, base=base)
    receipt = screen(cache, key, tmp)
    path.unlink()
    return receipt


def prepare(cache, jobs, wait, transient=()):
    folder = cache / "density1b"
    (folder / "screen").mkdir(mode=0o700, exist_ok=True)
    pending = {k: INPUTS[k] for k in transient} if transient else dict(INPUTS)
    tasks = {}
    deadline = time.monotonic() + wait
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        while pending or tasks:
            for key, data in list(pending.items()):
                if transient or (folder / (data["sha256"] + ".parquet")).is_file():
                    tasks[key] = pool.submit(stream if transient else screen, cache, key)
                    del pending[key]
            for key, task in list(tasks.items()):
                if task.done():
                    info = task.result()
                    print(key, info["rows"], info["candidates"], info["tokens"], flush=True)
                    del tasks[key]
            if pending and time.monotonic() >= deadline:
                raise TimeoutError("missing verified inputs: " + ", ".join(pending))
            if pending or tasks:
                time.sleep(2)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--transient", nargs="+", choices=tuple(INPUTS))
    parser.add_argument("--wait", type=int, default=0, help="seconds to wait for missing shards")
    args = parser.parse_args()
    prepare(args.cache, args.jobs, args.wait, args.transient)
