# SPDX-License-Identifier: Apache-2.0
"""Stage deterministic nonrepeating contexts from the verified local Education 1B mix."""
import argparse
import hashlib
import json
import sys
from itertools import islice
from pathlib import Path

import numpy as np

from mindseed import local, mix, pack

ROOT = "774c803a8379a2866d413b7ea4675b51b15d71cf83608bd18e79ad46b4369512"


def heldout(rows, tokenizer, count=8):
    """One context per distinct document excluded by cache_smol.materialize."""
    seen = set()
    for row in rows:
        text = row["text"]
        if not text or "\x00" in text or len(text) > 500_000:
            continue
        digest = hashlib.sha256(text.encode()).digest()
        if digest[0] >= 4 or digest in seen:
            continue
        ids = tokenizer.encode(text, add_bos=True, add_eos=True)
        if len(ids) < 1025:
            continue
        seen.add(digest)
        yield np.asarray(ids[:1025], dtype="<u2").tobytes()
        if len(seen) == count:
            return
    raise ValueError("not enough distinct evaluation documents")


def prepare_eval(shards, vocab, dest):
    import sentencepiece as spm

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import cache_smol as cache

    tok = spm.SentencePieceProcessor(model_proto=vocab)
    sources = json.loads((cache.REPO / "data/sources.json").read_bytes())

    def read(name):
        return cache.shard(name, sources, shards, offline=True)

    path = dest / "heldout.u16"
    bank = bytearray()
    for name in cache.NAMES:
        rows = (cache.python_rows(read, sources["shards"]) if name == "python-edu"
                else cache.prose(read(name)))
        bank.extend(b"".join(heldout(rows, tok)))
    pack.atomic(path, bytes(bank))
    print("heldout", local.file_hash(path))


def prepare(folder, dest, shards=None):
    manifest = mix.load(folder, ROOT)
    vocab = mix.verify(folder, manifest)
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    streams = {n: np.memmap(folder / (n + ".u16"), dtype="<u2", mode="r")
               for n in mix.TARGETS}
    windows = mix.batches(streams, mix.TARGETS, 16, 1024, 42)
    path = dest / "windows.u16"
    steps = 8192 if shards else 2048
    with path.open("xb") as out:
        for rows, counts in islice(windows, steps):
            if counts != [1024] * 16 or rows.max() >= 25600:
                raise ValueError("wrong token ranges")
            out.write(rows.astype("<u2").tobytes())
    if path.stat().st_size != steps * 16 * 1025 * 2:
        raise ValueError("incomplete source")
    pack.atomic(dest / "tokenizer.model", vocab)
    print(local.file_hash(path), pack.digest(vocab))
    if shards:
        prepare_eval(shards, vocab, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--shards", type=Path, help="Build ms-124m cache and held-out bank offline")
    args = parser.parse_args()
    prepare(args.folder, args.dest, args.shards)
