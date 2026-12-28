# SPDX-License-Identifier: Apache-2.0
"""Content-addressed readable files. No network, model loading, or code execution."""

import codecs
import hashlib
import json
import re
import shutil
import stat
import sys
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path

if sys.version_info >= (3, 14):
    from compression import zstd
else:
    from backports import zstd

CHUNK = 64 * 1024 * 1024
MAX_MANIFEST = 32 * 1024 * 1024
FORMAT = "mindseed/text-v1"
HEX = re.compile("[a-f0-9]{64}")
EXTENSIONS = {".md", ".txt", ".py", ".json", ".jsonl"}


def canonical(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def merkle(manifest: dict) -> str:
    # Separate leaf, branch and root domains. Promote an odd final node unchanged.
    nodes = [hashlib.sha256(b"\x00" + canonical(f)).digest() for f in manifest["files"]]
    if not nodes:
        raise ValueError("no nonempty text files")
    while len(nodes) > 1:
        pairs = [hashlib.sha256(b"\x01" + a + b).digest()
                 for a, b in zip(nodes[::2], nodes[1::2])]
        nodes = pairs + (nodes[-1:] if len(nodes) % 2 else [])
    meta = {k: manifest[k] for k in ("format", "chunk_bytes", "source", "license")}
    return digest(b"\x02" + canonical(meta) + b"\x00" + nodes[0])


def valid_name(name: str) -> bool:
    return (isinstance(name, str) and all(p not in ("", ".", "..") and not p.startswith(".")
                                         for p in name.split("/"))
            and not any(c in name for c in "\\:\x00\r\n")
            and Path(name).suffix.lower() in EXTENSIONS)


def validate(m: dict, expected: str | None = None) -> None:
    keys = {"format", "chunk_bytes", "source", "license", "files", "root"}
    if (not isinstance(m, dict) or set(m) != keys or m["format"] != FORMAT
            or type(m["chunk_bytes"]) is not int or m["chunk_bytes"] != CHUNK
            or not isinstance(m["files"], list)
            or not all(isinstance(m[k], str) and m[k].strip() for k in ("source", "license"))):
        raise ValueError("invalid manifest header")
    prev = ""
    for f in m["files"]:
        if (not isinstance(f, dict) or set(f) != {"path", "size", "chunks"}
                or not valid_name(f["path"]) or f["path"] <= prev
                or type(f["size"]) is not int or f["size"] <= 0
                or not isinstance(f["chunks"], list)
                or len(f["chunks"]) != (f["size"] + CHUNK - 1) // CHUNK
                or not all(isinstance(h, str) and HEX.fullmatch(h) for h in f["chunks"])):
            raise ValueError("invalid, duplicate or unordered file entry")
        prev = f["path"]
    if m["root"] != merkle(m) or (expected is not None and m["root"] != expected):
        raise ValueError("manifest root mismatch")


def limited(path: Path, limit: int) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected regular file: {path.name}")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("file exceeds size limit")
    return data


def load(path: Path, expected: str | None = None) -> dict:
    m = json.loads(limited(path, MAX_MANIFEST).decode("utf-8"))
    validate(m, expected)
    return m


def files(folder: Path) -> Iterator[Path]:
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("select a real directory, not a link")
    for p in sorted(folder.iterdir(), key=lambda x: x.name):
        if p.name.startswith(".") or p.name in {"node_modules", "__pycache__"}:
            continue
        mode = p.lstat().st_mode
        if stat.S_ISLNK(mode) or (hasattr(p, "is_junction") and p.is_junction()):
            raise ValueError("links are not allowed in a corpus")
        if stat.S_ISDIR(mode):
            yield from files(p)
        elif p.suffix.lower() in EXTENSIONS:
            if not stat.S_ISREG(mode):
                raise ValueError("expected a regular text file")
            yield p


def parts(path: Path) -> Iterator[bytes]:
    decoder = codecs.getincrementaldecoder("utf-8")()
    with path.open("rb") as src:
        while block := src.read(CHUNK):
            if b"\x00" in block:
                raise ValueError("binary data in text input")
            decoder.decode(block)
            yield block
        decoder.decode(b"", final=True)


def atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            tmp = Path(temp.name)
            temp.write(data)
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def scan(folder: Path, source: str, license_id: str, out: Path | None = None) -> dict:
    entries = []
    for path in files(folder):
        name = path.relative_to(folder).as_posix()
        if not valid_name(name):
            raise ValueError("unsupported filename")
        size, hashes = 0, []
        for block in parts(path):
            h = digest(block)
            size += len(block)
            hashes.append(h)
            if out is not None:
                dest = out / "chunks" / (h + ".zst")
                if not dest.exists():
                    atomic(dest, zstd.compress(block, level=5))
        if size:
            entries.append({"path": name, "size": size, "chunks": hashes})
    m = {"format": FORMAT, "chunk_bytes": CHUNK, "source": source, "license": license_id,
         "files": sorted(entries, key=lambda f: f["path"])}
    m["root"] = merkle(m)
    validate(m)
    return m


def sizes(f: dict) -> Iterator[tuple[str, int]]:
    for index, h in enumerate(f["chunks"]):
        yield h, min(CHUNK, f["size"] - index * CHUNK)


def unpack_block(blob: bytes, h: str, size: int) -> bytes:
    try:
        dec = zstd.ZstdDecompressor(options={zstd.DecompressionParameter.window_log_max: 26})
        data = dec.decompress(blob, max_length=size + 1)
    except zstd.ZstdError as exc:
        raise ValueError("invalid zstd frame") from exc
    if not dec.eof or dec.unused_data or len(data) != size or digest(data) != h:
        raise ValueError("chunk integrity check failed")
    return data


def read_chunk(folder: Path, h: str, size: int) -> bytes:
    blob = limited(folder / "chunks" / (h + ".zst"), size + 1024 * 1024)
    return unpack_block(blob, h, size)


def read_file(folder: Path, f: dict, *, raw: bool = False) -> Iterator[bytes]:
    if raw:
        # A personal file might change between the initial scan and training.
        path = folder / f["path"]
        if path.is_symlink() or not path.resolve().is_relative_to(folder.resolve()):
            raise ValueError("personal input path changed")
        with path.open("rb") as src:
            for h, size in sizes(f):
                data = src.read(size)
                if len(data) != size or digest(data) != h:
                    raise ValueError("personal input changed; scan again")
                yield data
            if src.read(1):
                raise ValueError("personal input grew; scan again")
    else:
        for h, size in sizes(f):
            yield read_chunk(folder, h, size)


def verify(folder: Path, m: dict) -> None:
    validate(m)
    for f in m["files"]:
        decoder = codecs.getincrementaldecoder("utf-8")()
        for block in read_file(folder, f):
            if b"\x00" in block:
                raise ValueError("binary data in corpus")
            decoder.decode(block)
        decoder.decode(b"", final=True)


def manifest_bytes(m: dict) -> bytes:
    data = (json.dumps(m, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode()
    if len(data) > MAX_MANIFEST:
        raise ValueError("too many files: group short records into larger text files")
    return data


def pack(folder: Path, dest: Path, source: str, license_id: str,
         bundle: Callable[[Path], None] | None = None) -> dict:
    if dest.exists() or dest.resolve().is_relative_to(folder.resolve()):
        raise ValueError("choose a new pack path outside the source")
    dest.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=dest.parent))
    try:
        m = scan(folder, source, license_id, stage)
        atomic(stage / "manifest.json", manifest_bytes(m))
        verify(stage, m)
        if bundle:
            bundle(stage)
        stage.rename(dest)
        return m
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def approved_root(pack_dir: Path, catalog: Path) -> str:
    """Read pins only from a separate, operator-trusted catalog."""
    registry = json.loads(limited(catalog, MAX_MANIFEST))
    if (not isinstance(registry, dict) or registry.get("format") != "mindseed/catalog-v1"
            or not isinstance(registry.get("approved"), dict)):
        raise ValueError("invalid operator catalog")
    m = load(pack_dir / "manifest.json")
    if registry["approved"].get(m["source"]) != {"root": m["root"], "license": m["license"]}:
        raise ValueError("source, license and root must match an approved catalog entry")
    return m["root"]


def delta_size(base: dict, delta: dict | None) -> dict:
    """Only count unique, non-public bytes. Never return private paths or chunks."""
    seen = {h for f in base["files"] for h in f["chunks"]}
    total = unique = missing = 0
    if delta:
        for f in delta["files"]:
            for h, size in sizes(f):
                total += size
                if h not in seen:
                    seen.add(h)
                    missing += 1
                    unique += size
    return {"raw_bytes": total, "new_chunks": missing, "new_raw_bytes": unique}


def warm(pack_dir: Path, store: Path, expected: str) -> int:
    """Preload only operator-approved public packs, never a client-provided delta."""
    if not isinstance(expected, str) or not HEX.fullmatch(expected):
        raise ValueError("expected an approved root")
    m = load(pack_dir / "manifest.json", expected)
    added = 0
    for f in m["files"]:
        for h, size in sizes(f):
            name = Path("chunks") / (h + ".zst")
            if not (store / name).exists():
                blob = limited(pack_dir / name, size + 1024 * 1024)
                unpack_block(blob, h, size)
                atomic(store / name, blob)
                added += 1
    verify(store, m)
    atomic(store / "manifests" / (expected + ".json"), manifest_bytes(m))
    return added
