# SPDX-License-Identifier: Apache-2.0
"""Fetch only the pinned public FinePhrase source/teacher text pairs."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[1] / "data/distill500/sources.json"
REV = "78cf4a5ed0099214979c094c963e699c19163838"
BASE = f"https://huggingface.co/datasets/HuggingFaceFW/finephrase/resolve/{REV}"


def entries():
    spec = json.loads(MANIFEST.read_bytes())
    if spec["dataset"] != "HuggingFaceFW/finephrase" or spec["revision"] != REV:
        raise ValueError("unexpected source")
    rows = spec["shards"]
    if len({s["sha256"] for s in rows}) != len(rows):
        raise ValueError("duplicate source")
    for row in rows:
        if not (
            re.fullmatch(r"(faq|tutorial)/[0-9_]+\.parquet", row["path"])
            and re.fullmatch("[0-9a-f]{64}", row["sha256"])
            and 0 < row["bytes"] < 350_000_000
        ):
            raise ValueError("bad shard metadata")
    return rows


def checked(path, row):
    if path.is_symlink() or path.stat().st_size != row["bytes"]:
        raise ValueError("unexpected file size or symlink")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != row["sha256"]:
            raise ValueError("unexpected shard hash")
    return path


def fetch(folder, row, *, base=BASE):
    path = folder / (row["sha256"] + ".parquet")
    if not path.exists():
        stage = path.with_suffix(".part")
        if stage.is_symlink():
            raise ValueError("unexpected staging link")
        subprocess.run(
            [
                "curl",
                "-q",
                "-fsSL",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--max-filesize",
                str(row["bytes"]),
                "--retry",
                "2",
                "--connect-timeout",
                "20",
                "--max-time",
                "240",
                "--output",
                stage,
                base + "/" + row["path"],
            ],
            check=True,
        )
        checked(stage, row).replace(path)
    else:
        checked(path, row)
    return row["path"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--jobs", type=int, choices=range(1, 7), default=4)
    args = parser.parse_args()
    os.umask(0o077)
    args.folder.mkdir(parents=True, exist_ok=True)
    rows = entries()
    needed = sum(
        r["bytes"] for r in rows if not (args.folder / (r["sha256"] + ".parquet")).exists()
    )
    if shutil.disk_usage(args.folder).free < needed + 10 * 1024**3:
        parser.error("insufficient space to fetch the shards and build the mix")
    with ThreadPoolExecutor(args.jobs) as pool:
        work = [pool.submit(fetch, args.folder, row) for row in rows]
        for i, task in enumerate(as_completed(work), 1):
            print(i, len(rows), task.result(), flush=True)


if __name__ == "__main__":
    main()
