# SPDX-License-Identifier: Apache-2.0
"""Verify downloaded editing data against a manifest in this checkout."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[1] / "data/editing/manifests/synthetic.json"


def verify(directory, manifest, *, inspect=None):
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
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise TypeError(f"{path.name}:{count}: not an object")
                    if inspect is not None:
                        inspect(row)
        if count != expected["rows"]:
            raise ValueError(f"{path.name}: row count mismatch")
        print(f"{path.name}: {count:,} rows OK")
        total += count
    return total


def verify_restarts(directory, manifests):
    expected = json.loads((manifests / "editing.json").read_bytes())["probes"]
    archive = json.loads((manifests / "restarts.json").read_bytes())
    counts = {"stops": 0, "writes": 0}

    def inspect(row):
        turns = row["turns"]
        if not 1 <= len(turns) <= 4:
            raise ValueError("unexpected trajectory length")
        for i, turn in enumerate(turns):
            zero = turn["prompt"] == "ReLU probe errors: 0 0 0 0 0 0 0 0\nMixed coefficients and action:"
            stop = turn["answer"] == "0 0 stop"
            if zero != stop or (stop and i != len(turns) - 1):
                raise ValueError("invalid terminal turn")
            counts["stops" if stop else "writes"] += 1

    total = verify(directory, {"restarts": archive}, inspect=inspect)
    if total != expected["records"] or any(counts[k] != expected[k] for k in counts):
        raise ValueError("incorrect interactive balance")
    print(f"{counts['writes']:,} writes and {counts['stops']:,} stops")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--corrections", action="store_true", help="verify the MS-100M release")
    mode.add_argument("--wsp100", action="store_true", help="verify the mixed WSP curriculum")
    mode.add_argument("--restarts", action="store_true", help="verify balanced editing trajectories")
    args = parser.parse_args()
    if args.restarts:
        verify_restarts(args.directory, MANIFEST.parents[2] / "wsp100/restarts")
    elif args.wsp100:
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
