# SPDX-License-Identifier: Apache-2.0
"""Cache immutable public train shards, verifying size and SHA-256 before use."""

import argparse
import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fetch_distill500 import checked

DATA = Path(__file__).resolve().parents[1] / "data/density1b"
INPUTS = json.loads((DATA / "sources.json").read_bytes())


def metadata(key):
    item = INPUTS[key]
    base, path = item["url"].rsplit("/", 1)
    if not base.startswith("https://huggingface.co/datasets/HuggingFaceTB/") or not path.startswith(
        "train-"
    ):
        raise ValueError("expected a public training shard")
    return base, {"path": path, "sha256": item["sha256"], "bytes": item["size"]}


def verified(root, key):
    _, row = metadata(key)
    return checked(root / (row["sha256"] + ".parquet"), row)


def fetch(folder, row, *, base):
    path = folder / (row["sha256"] + ".parquet")
    if path.exists():
        return checked(path, row)
    stage = path.with_suffix(".part")
    if stage.is_symlink() or path.is_symlink():
        raise ValueError("unexpected link in cache")
    if not stage.exists() or stage.stat().st_size < row["bytes"]:
        cmd = [
            "curl",
            "-q",
            "-fsSL",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--max-filesize",
            str(row["bytes"]),
            "--connect-timeout",
            "20",
            "--max-time",
            "1800",
            "--retry",
            "2",
            "--output",
            stage,
            base + "/" + row["path"],
        ]
        attempt = subprocess.run([*cmd, "--continue-at", "-"], check=False)
        if attempt.returncode == 33:  # This mirror cannot resume.
            subprocess.run(cmd, check=True)
        else:
            attempt.check_returncode()
    return checked(stage, row).replace(path)


def download(cache):
    folder = cache / "density1b"
    folder.mkdir(mode=0o700, exist_ok=True)
    required = sum(
        item["size"]
        for item in INPUTS.values()
        if not (folder / (item["sha256"] + ".parquet")).exists()
    )
    if shutil.disk_usage(folder).free < required + 6 * 1024**3:
        raise ValueError("keep at least six GiB free for assembly")

    def save(key):
        base, row = metadata(key)
        fetch(folder, row, base=base)
        print(key, "verified", flush=True)

    with ThreadPoolExecutor(max_workers=3) as workers:
        list(workers.map(save, INPUTS))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    download(parser.parse_args().cache)
