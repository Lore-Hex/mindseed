# SPDX-License-Identifier: Apache-2.0
"""Local lexical lookup. The index ranks offsets; only checked source bytes are quoted."""
import re
import sqlite3
import tempfile
from contextlib import closing, contextmanager
from pathlib import Path

from . import local, pack

WINDOW = 1024
OVERLAP = 128
STOP = {"a", "an", "the", "and", "of", "for", "from", "to", "in", "at", "is", "are",
        "was", "were", "do", "does", "did", "can", "what", "when", "where", "who",
        "which", "how", "why", "please"}


def passages(blocks):
    """Byte offsets stay exact even when a UTF-8 character straddles two chunks."""
    carry, offset = b"", 0
    for block in blocks:
        data, pos = carry + block, 0
        if b"\0" in data:
            raise ValueError("binary data in text input")
        while pos < len(data):
            end = data.find(b"\n", pos, pos + WINDOW + 1)
            if end != -1:
                following = end + 1
            elif pos + WINDOW < len(data):
                end = pos + WINDOW
                while data[end] & 0xC0 == 0x80:
                    end -= 1
                    if end <= pos + OVERLAP:
                        raise ValueError("invalid UTF-8 in text input")
                following = end - OVERLAP
                while data[following] & 0xC0 == 0x80:
                    following += 1
            else:
                break
            line = data[pos:end].removesuffix(b"\r")
            if line.strip():
                yield offset + pos, line
            pos = following
        carry, offset = data[pos:], offset + pos
    if carry.strip():
        yield offset, carry


def populate(db, folder, manifest, raw):
    db.execute("PRAGMA temp_store=MEMORY")
    db.execute("CREATE TABLE identity(root TEXT)")
    db.execute("INSERT INTO identity VALUES (?)", (manifest["root"],))
    db.execute("CREATE TABLE refs(file INTEGER, start INTEGER, size INTEGER)")
    db.execute("CREATE VIRTUAL TABLE words USING fts5(body, content='', tokenize='porter unicode61')")
    for i, entry in enumerate(manifest["files"]):
        for start, data in passages(pack.read_file(folder, entry, raw=raw)):
            row = db.execute("INSERT INTO refs VALUES (?,?,?)", (i, start, len(data)))
            db.execute("INSERT INTO words(rowid,body) VALUES (?,?)",
                       (row.lastrowid, data.decode("utf-8")))
    db.commit()


@contextmanager
def index(folder, manifest, *, raw, persist):
    if not persist:
        if sum(f["size"] for f in manifest["files"]) > 128 * 1024**2:
            raise ValueError("in-memory lookup limit is 128 MiB; select fewer notes" if raw
                             else "use --cache-index for public packs larger than 128 MiB")
        with closing(sqlite3.connect(":memory:")) as db:
            populate(db, folder, manifest, raw)
            yield db
        return
    if raw:
        raise ValueError("cannot persist personal notes")
    cache = local.cache_dir()
    path = cache / ("lookup-v1-" + manifest["root"] + ".sqlite")
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            stage = Path(tmp) / "index"
            stage.touch(mode=0o600)
            with closing(sqlite3.connect(stage)) as db:
                populate(db, folder, manifest, False)
            stage.replace(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("invalid lookup cache")
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA temp_store=MEMORY")
        if db.execute("SELECT root FROM identity").fetchone() != (manifest["root"],):
            raise ValueError("lookup cache root mismatch")
        yield db


def excerpts(folder, manifest, hits, raw):
    # Group reads so several hits on a 64 MiB chunk pay for one verification.
    needed = {}
    results = []
    for i, start, size in hits:
        if (not all(type(n) is int for n in (i, start, size)) or not 0 <= i < len(manifest["files"])
                or not 1 <= size <= WINDOW or start < 0 or start + size > manifest["files"][i]["size"]):
            raise ValueError("invalid lookup offset")
        dest = bytearray()
        results.append((i, start, size, dest))
        for chunk in range(start // pack.CHUNK, (start + size - 1) // pack.CHUNK + 1):
            needed.setdefault(i, {}).setdefault(chunk, []).append((start, start + size, dest))
    for i, chunks in needed.items():
        entry = manifest["files"][i]
        if raw:
            blocks = enumerate(pack.read_file(folder, entry, raw=True))
        else:
            blocks = ((n, pack.read_chunk(folder, h, size))
                      for n, (h, size) in enumerate(pack.sizes(entry)) if n in chunks)
        for n, block in blocks:
            offset = n * pack.CHUNK
            for begin, end, dest in chunks.get(n, []):
                dest.extend(block[max(0, begin - offset):end - offset])
    seen = set()
    for i, start, size, data in results:
        if len(data) != size:
            raise ValueError("incomplete lookup excerpt")
        text = data.decode("utf-8")
        if text not in seen:
            seen.add(text)
            yield {"file": manifest["files"][i]["path"], "start": start,
                   "end": start + size, "text": text}


def lookup(folder, manifest, query, *, delta=None, persist=False, limit=3):
    if not 1 <= limit <= 10 or len(query) > 512:
        raise ValueError("use 1 to 10 matches and at most 512 query characters")
    terms = dict.fromkeys(t for t in re.findall(r"[^\W_]+", query.lower()) if t not in STOP)
    if not 1 <= len(terms) <= 24:
        raise ValueError("use 1 to 24 search terms")
    expression = " AND ".join(f'"{t}"' for t in terms)

    def search(path, m, raw):
        pack.validate(m)
        with index(path, m, raw=raw, persist=persist and not raw) as db:
            rows = db.execute(
                "SELECT file,start,size FROM refs JOIN words ON refs.rowid=words.rowid "
                "WHERE words MATCH ? ORDER BY rank,words.rowid LIMIT ?", (expression, 4 * limit)
            ).fetchall()
        return list(excerpts(path, m, rows, raw))[:limit]

    try:
        result = {"root": manifest["root"], "base": search(folder, manifest, False)}
        if delta is not None:
            result["notes"] = search(delta, pack.scan(delta, "personal", "private"), True)
        return result
    except sqlite3.Error as e:
        raise ValueError("lookup failed; check SQLite FTS5 support and the local index") from e
