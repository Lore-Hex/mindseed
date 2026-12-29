# SPDX-License-Identifier: Apache-2.0
"""Verify downloaded editing data against a manifest in this checkout."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[1] / "data/editing/manifests/synthetic.json"


def verify(directory, manifest):
    total = 0
    for name, expected in manifest.items():
        path = directory / (name + ".jsonl.gz")
        if path.stat().st_size != expected["bytes"]:
            raise ValueError(f"{path.name}: compressed size mismatch")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected["sha256"]:
                raise ValueError(f"{path.name}: SHA-256 mismatch")
            stream.seek(0)
            count = 0
            with gzip.GzipFile(fileobj=stream) as rows:
                for count, line in enumerate(rows, 1):
                    if not isinstance(json.loads(line), dict):
                        raise TypeError(f"{path.name}:{count}: not an object")
        if count != expected["rows"]:
            raise ValueError(f"{path.name}: row count mismatch")
        print(f"{path.name}: {count:,} rows OK")
        total += count
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--corrections", action="store_true", help="verify the MS-100M release")
    mode.add_argument("--wsp100", action="store_true", help="verify the mixed WSP curriculum")
    args = parser.parse_args()
    if args.wsp100:
        path = MANIFEST.parents[2] / "wsp100/synthetic.json"
        print(f"{verify(args.directory, json.loads(path.read_bytes())):,} WSP records")
    elif args.corrections:
        path = MANIFEST.parents[2] / "corrections/corrections.json"
        parts = json.loads(path.read_text(encoding="utf-8"))
        expected = {f"corrections-{i}": part["archive"] for i, part in enumerate(parts, 1)}
        print(f"{verify(args.directory, expected):,} correction records")
    else:
        rows = verify(args.directory, json.loads(MANIFEST.read_text(encoding="utf-8")))
        print(f"{rows:,} rows including reference transitions")
