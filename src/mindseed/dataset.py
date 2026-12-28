# SPDX-License-Identifier: Apache-2.0
"""Bounded text inputs. Only data crosses the attested connection, never paths or code to run."""
import json
from pathlib import Path

from . import pack

LIMIT = 4 * 1024 * 1024
HEADER = 4096
WINDOWS = "c2cc245043197e33758d044efc32961adda89d394216f064308f9f39c0e681ed"
VOCAB = "ecb22928474dc51fa068a99b6ff6df8cdeab40dfd096ba92d6e3eb1c9bdbdd45"
EDUCATION = bytes.fromhex(WINDOWS)
MAX_STEPS = 2048
ROWS = 16
CONTEXT = 1024
MAX_TARGETS = MAX_STEPS * ROWS * CONTEXT
WINDOWS_124 = "c46748780e538ee6769b3699de14d2a85604d4b0461a4ba37b9aef909940cc36"
HELDOUT = "b2ef72864540ab347511eeb5bb2849fb1eb54b36ace634505f2f0b40f142d47c"
EDUCATION_124 = bytes.fromhex(WINDOWS_124)
STEPS_124 = 8192
LOOP_124 = 120
EVAL_ROWS = 8
VM_SECONDS_124 = 600
SOURCES = {
    "fineweb-edu-dedup": ("a825b1f21589b5fc915ae599cce73df3ca77ce861791192386fd17c6b041c116", 227),
    "cosmopedia-v2": ("3f3394f5dc1ff7fc5ae87d11695f6a91359fd6a7e26da8514c98e877b7defffe", 84),
    "python-edu": ("67f67d8eb6ca56c0979d3b91ad86ef62c24692ac52e54d4fa6f74eb5fdd9b8a6", 25),
}


def education_124_info(image):
    return {"profile": "ms-124m", "image": image, "windows_sha256": WINDOWS_124,
            "max_targets": STEPS_124 * ROWS * CONTEXT, "loop_seconds": LOOP_124,
            "heldout_sha256": HELDOUT, "heldout_targets": len(SOURCES) * EVAL_ROWS * CONTEXT,
            "max_vm_seconds": VM_SECONDS_124}


def parse(body):
    line, sep, text = body.partition(b"\n")
    if not sep or len(line) > HEADER or b"\x00" in text:
        raise ValueError("invalid dataset envelope")
    text.decode("utf-8")
    pieces = json.loads(line)
    if not isinstance(pieces, list) or len(pieces) > 16 or line != pack.canonical(pieces):
        raise ValueError("invalid selection")
    size = len(text)
    for part in pieces:
        if not isinstance(part, list) or len(part) != 3:
            raise ValueError("use source:piece:bytes")
        name, index, length = part
        if (not isinstance(name, str) or name not in SOURCES or type(index) is not int
                or not 0 <= index < SOURCES[name][1] or type(length) is not int or length < 8):
            raise ValueError("unknown source, invalid piece index or byte limit")
        size += length + 1
    if not 1 <= size <= LIMIT:
        raise ValueError("select 1 byte to 4 MiB total including separators; sample explicitly")
    return pieces, text, size


def inputs(paths, pieces):
    refs = []
    for spec in pieces:
        name, index, length = spec.split(":")
        refs.append([name, int(index), int(length)])
    text = bytearray()

    def append(data):
        if not data:
            return
        if text:
            text.extend(b"\n")
        text.extend(data)
        if len(text) > LIMIT:
            raise ValueError("more than 4 MiB; select a smaller sample")

    for path in paths:
        if path.is_symlink():
            raise ValueError("no links in training inputs")
        if ((path / "training/evaluation.json").exists() or
                ((path / "evaluation.json").exists() and (path / "manifests").exists())):
            raise ValueError("do not submit an offline Education drive as a text folder")
        if path.is_file():
            append(pack.limited(path, LIMIT))
        elif (path / "manifest.json").exists():
            m = pack.load(path / "manifest.json")
            for entry in m["files"]:
                if entry["size"] > LIMIT:
                    raise ValueError("large pack: use --piece or select a smaller text sample")
                for block in pack.read_file(path, entry):
                    append(block)
        else:
            files = list(pack.files(path))
            if not files:
                raise ValueError("empty text folder; pass individual UTF-8 files explicitly")
            for file in files:
                append(pack.limited(file, LIMIT))
    body = pack.canonical(refs) + b"\n" + text
    parse(body)
    return body


def materialize(body, store=Path("/opt/mindseed-bases")):
    pieces, text, _ = parse(body)
    parts = [text] if text else []
    for name, index, length in pieces:
        root, _ = SOURCES[name]
        manifest = pack.load(store / "manifests" / (root + ".json"), root)
        entry = manifest["files"][index]
        # Unpack and hash the entire pinned chunk before reading even a prefix.
        lines = b"".join(pack.read_file(store, entry)).splitlines()
        sample = bytearray()
        for line in lines:
            sample.extend(json.loads(line)["text"].encode("utf-8"))
            sample.extend(b"\n")
            if len(sample) >= length:
                break
        if len(sample) < length:
            raise ValueError("piece has less text than requested")
        # Only the final partial code point may be discarded.
        parts.append(sample[:length].decode("utf-8", errors="ignore").encode())
    return b"\n".join(parts)
