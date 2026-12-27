# SPDX-License-Identifier: Apache-2.0
"""Operator-only, pinned SmolLM import. Never execute code found in a dataset."""
import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from mindseed import hf_cache, pack

NAMES = ("fineweb-edu-dedup", "cosmopedia-v2", "python-edu")
LICENSES = {"Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause", "ISC", "Unlicense", "CC0-1.0"}


def shard(name, sources, folder, offline):
    repo, path, size, sha = sources["shards"][name]
    project, revision = sources["repositories"][repo]
    local = folder / f"{name}.parquet"
    if not local.exists():
        if offline:
            raise ValueError(f"offline: missing {name}")
        print("Fetching", name, flush=True)
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            temp_file = Path(temp) / "source"
            hf_cache.fetch({"repository": project, "revision": revision, "path": path,
                            "size": size}, temp_file)
            verify(temp_file, size, sha)
            temp_file.rename(local)
    else:
        verify(local, size, sha)
    import pyarrow.parquet as pq

    return pq.ParquetFile(local)


def verify(path, size, sha):
    with path.open("rb") as f:
        if path.stat().st_size != size or hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError(f"source integrity check failed: {path.name}")


def prose(source):
    for batch in source.iter_batches(columns=["text"], batch_size=2048):
        for text in batch.column(0).to_pylist():
            if text:
                yield {"text": text.strip()}


def permitted(row):
    licenses = row["detected_licenses"]
    return bool(row["license_type"] == "permissive" and licenses and set(licenses) <= LICENSES)


def valid_code(row, expected):
    data = row["text"].encode()
    # SHA-1 here identifies an upstream Software Heritage object only.
    # Pinned SHA-256 digests authenticate every complete source shard.
    return (expected == (row["repo_name"], row["path"], len(data))
            and row["path"].endswith(".py")
            and hashlib.sha1(data, usedforsecurity=False).hexdigest() == row["blob_id"])


def python_rows(read, keys):
    import pyarrow.compute as pc

    allowed = {}
    for name in keys:
        if not name.startswith("license"):
            continue
        cols = ["blob_id", "license_type", "detected_licenses", "repo_name", "path"]
        for batch in read(name).iter_batches(columns=cols, batch_size=65536):
            good = pc.equal(batch.column("license_type"), "permissive")
            for row in batch.filter(good).to_pylist():
                if permitted(row):
                    allowed[row["blob_id"]] = (row["detected_licenses"], row["repo_name"], row["path"])
        print(name, len(allowed), "permissive IDs", flush=True)
    ids = {}
    cols = ["blob_id", "repo_name", "path", "length_bytes", "int_score"]
    for batch in read("python-edu").iter_batches(columns=cols):
        for blob, repo, path, size, score in zip(*[c.to_pylist() for c in batch.columns], strict=True):
            if blob in allowed and score >= 4:
                ids[blob] = (repo, path, size)
    print(len(ids), "IDs in the official Python-Edu index", flush=True)
    for name in keys:
        if name.startswith("pytext"):
            for batch in read(name).iter_batches(columns=["blob_id", "repo_name", "path", "text"],
                                                  batch_size=4096):
                for row in batch.to_pylist():
                    blob = row["blob_id"]
                    if blob in ids and valid_code(row, ids[blob]):
                        licenses, repo, path = allowed[blob]
                        yield {**row, "licenses": licenses, "license_repo": repo,
                               "license_path": path}


def materialize(rows, folder):
    # One readable JSON document per line. A file fits in one verified pack block.
    seen = set()
    buf = bytearray()
    count = 0

    def flush():
        nonlocal count
        if buf:
            (folder / f"part-{count:05d}.txt").write_bytes(buf)
            buf.clear()
            count += 1

    for row in rows:
        text = row["text"]
        if not text or "\x00" in text or len(text) > 500_000:
            continue
        key = hashlib.sha256(text.encode()).digest()
        if key[0] < 4 or key in seen:
            continue
        seen.add(key)
        buf.extend(pack.canonical(row))
        buf.append(10)
        if len(buf) >= 16 * 1024**2:
            flush()
    flush()
    return len(seen)


def ensure(name, store, shards, expected, *, offline):
    sources = json.loads((REPO / "data/sources.json").read_bytes())
    if expected:
        path = store / "manifests" / (expected + ".json")
        if path.exists():
            pack.verify(store, pack.load(path, expected))
            return {"name": name, "root": expected, "hit": True}

    def read(key):
        return shard(key, sources, shards, offline)

    store.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=store) as stage:
        raw = Path(stage) / "records"
        raw.mkdir()
        rows = python_rows(read, sources["shards"]) if name == "python-edu" else prose(read(name))
        docs = materialize(rows, raw)
        data = Path(stage) / "prepared"
        label = "ODC-By-1.0; retain underlying content licenses"
        m = pack.scan(raw, sources["revision"] + "/" + name, label, data)
        pack.atomic(data / "manifest.json", pack.manifest_bytes(m))
        chunks = pack.warm(data, store, expected or m["root"])
        return {"name": name, "root": m["root"], "documents": docs, "new_chunks": chunks,
                "raw_bytes": sum(f["size"] for f in m["files"]), "hit": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--shards", type=Path, required=True)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--derive", action="store_true", help="curator only: derive new roots")
    parser.add_argument("--source", choices=NAMES)
    args = parser.parse_args()
    roots = {} if args.derive else json.loads((REPO / "data/mix.json").read_bytes())["roots"]
    for name in [args.source] if args.source else NAMES:
        result = ensure(name, args.store, args.shards, None if args.derive else roots[name],
                        offline=args.offline)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
