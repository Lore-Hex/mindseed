# SPDX-License-Identifier: Apache-2.0
"""Operator-only resolver. The USB launcher does not fetch Hugging Face data."""

import fcntl
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

from . import pack


def lookup(catalog: Path, root: str):
    if not pack.HEX.fullmatch(root):
        raise ValueError("expected a 64-hex public root")
    registry = json.loads(pack.limited(catalog, pack.MAX_MANIFEST))
    if registry.get("format") != "mindseed/catalog-v1":
        raise ValueError("invalid catalog")
    approved = registry["approved"]
    names = [k for k, v in approved.items() if v["root"] == root]
    if len(names) != 1:
        raise ValueError("unknown or ambiguous public root")
    name = names[0]
    spec = registry.get("snapshots", {}).get(name)
    if not spec:
        raise ValueError("no reviewed Hugging Face snapshot for this root")
    if (not re.fullmatch(r"[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+", spec["repository"])
            or not re.fullmatch(r"[a-f0-9]{40}", spec["revision"])
            or not re.fullmatch(r"(?:[a-zA-Z0-9_-]+/)*[a-zA-Z0-9_-]+\.parquet", spec["path"])
            or not re.fullmatch(r"[a-zA-Z0-9_-]+\.txt", spec["filename"])
            or not pack.HEX.fullmatch(spec["sha256"])
            or type(spec["size"]) is not int or not 0 < spec["size"] <= 4 * 1024**3
            or spec["recipe"] != "unique-text-holdout-v1"):
        raise ValueError("invalid snapshot recipe")
    return name, approved[name]["license"], spec


def fetch(spec: dict, path: Path):
    url = (f"https://huggingface.co/datasets/{spec['repository']}/resolve/"
           f"{spec['revision']}/{spec['path']}")
    subprocess.run(
        ["curl", "-q", "--proto", "=https", "--proto-redir", "=https", "-fsSL",
         "--max-redirs", "5", "--max-time", "600", "--max-filesize", str(spec["size"]),
         "-o", path, url], check=True,
    )


def prepare(parquet: Path, output: Path, spec: dict):
    if parquet.stat().st_size != spec["size"]:
        raise ValueError("unexpected snapshot size")
    with parquet.open("rb") as shard:
        if hashlib.file_digest(shard, "sha256").hexdigest() != spec["sha256"]:
            raise ValueError("unexpected snapshot digest")
    import pyarrow.parquet as pq

    source = pq.ParquetFile(parquet)
    output.mkdir(parents=True, exist_ok=False)
    (output / "train").mkdir()
    counts = {"train": 0, "heldout": 0}
    seen = set()
    with (output / "train" / spec["filename"]).open("xb") as train, (
        output / "heldout.txt"
    ).open("xb") as heldout:
        for batch in source.iter_batches(columns=["text"], batch_size=512):
            for row in batch.column(0).to_pylist():
                if not row or not row.strip() or "\x00" in row:
                    continue
                data = row.strip().encode("utf-8")
                key = hashlib.sha256(data).digest()
                if key in seen:
                    continue
                seen.add(key)
                is_eval = key[0] < 4
                counts["heldout" if is_eval else "train"] += 1
                (heldout if is_eval else train).write(data + b"\n\n")
    return counts


def ensure(root: str, store: Path, catalog: Path, *, offline: bool = False) -> dict:
    name, license_id, spec = lookup(catalog, root)
    locks = store / "locks"
    locks.mkdir(mode=0o700, parents=True, exist_ok=True)
    manifest = store / "manifests" / f"{root}.json"
    # A manifest is published atomically after all its chunks. Readers never queue.
    def hit():
        pack.verify(store, pack.load(manifest, root))
        return {"root": root, "hit": True, "download_bytes": 0}

    if manifest.exists():
        return hit()
    if offline:
        raise ValueError("offline: public base not cached")
    # Serialize cold fills across workers. A dead worker releases its file lock.
    with (locks / root).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if manifest.exists():
            return hit()
        with tempfile.TemporaryDirectory(dir=store) as tmp:
            stage = Path(tmp)
            shard = stage / "data.parquet"
            fetch(spec, shard)
            docs = prepare(shard, stage / "text", spec)
            base = stage / "pack"
            pack.pack(stage / "text/train", base, name, license_id)
            # Check the derived root before publishing even one chunk.
            added = pack.warm(base, store, root)
            return {"root": root, "hit": False, "download_bytes": spec["size"],
                    "new_chunks": added, "documents": docs}
