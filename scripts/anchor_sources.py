# SPDX-License-Identifier: Apache-2.0
"""Pinned public training inputs for the Anchor reading experiment."""

import argparse
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_distill500 import checked, fetch

MANIFEST = Path(__file__).resolve().parents[1] / "data/anchor1b/sources.json"
SOURCES = json.loads(MANIFEST.read_bytes())


def source(folder, name, *, download=False):
    item = SOURCES[name]
    if not (
        item["dataset"] in {"mbartolo/synQA", "UCLNLP/adversarial_qa", "wikimedia/wikipedia"}
        and re.fullmatch("[a-f0-9]{40}", item["revision"])
        and re.fullmatch("[a-f0-9]{64}", item["sha256"])
        and re.fullmatch(r"[\w.]+/train(?:/|-)[\d\w-]+\.parquet", item["path"])
        and 0 < item["bytes"] < 500_000_000
    ):
        raise ValueError("unexpected training source")
    if download:
        base = f"https://huggingface.co/datasets/{item['dataset']}/resolve/{item['revision']}"
        fetch(folder, item, base=base)
    return checked(folder / (item["sha256"] + ".parquet"), item)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    args.folder.mkdir(parents=True, exist_ok=True)
    for key in SOURCES:
        source(args.folder, key, download=True)
        print(key, "verified", flush=True)
