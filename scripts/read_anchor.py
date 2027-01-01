# SPDX-License-Identifier: Apache-2.0
"""Export only Anchor's new targets, one complete teaching unit per line."""

import argparse
import json
import os
import sys
import tempfile
from itertools import batched, chain, islice
from pathlib import Path

import numpy as np
import sentencepiece as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import assemble_anchor as a
from assemble_anchor import MARK, anchor_sources, local, pack, read_frames, reading


def groups(folder, spec):
    data = reading.checked(folder / "anchor.u16", spec["sha256"])
    ledger = reading.checked(folder / "passages.tsv", spec["passages_sha256"])
    reading.checked(anchor_sources.MANIFEST, spec["sources"])
    rows = read_frames(np.memmap(data, mode="r", dtype="<u2"))
    for name in a.previous.NEW:
        section = spec["retained"][name]
        if sum(map(len, islice(rows, section["records"]))) != section["targets"]:
            raise ValueError("retained section mismatch")
    with ledger.open(encoding="ascii") as f:
        for key, quota in (a.SPANS | a.WIKI).items():
            wiki = key in a.WIKI
            section = spec["wiki" if wiki else "spans"][key]
            count = section["records" if wiki else "groups"]
            width = section["records"] // count
            total = 0
            for _ in range(count):
                items = tuple(islice(rows, width))
                if len(items) != width or any(x[0] != 1 or x[-1] % MARK != 2 for x in items):
                    raise ValueError("invalid record")
                n = sum(map(len, items))
                total += n
                meta = {"kind": key, "targets": n}
                if wiki:
                    src, row, line = f.readline().split()
                    if src not in section["pool"]:
                        raise ValueError("invalid wiki reference")
                    meta.update(source=src, row=int(row), line=int(line))
                yield meta, items
            if total != quota or quota != section["targets"]:
                raise ValueError("incomplete section")
        if f.read(1) or next(rows, None) is not None:
            raise ValueError("extra data")


def export(folder, dest):
    spec = json.loads((folder / "inputs.json").read_bytes())
    if spec != json.loads((anchor_sources.MANIFEST.parent / "inputs.json").read_bytes()):
        raise ValueError("unexpected build")
    vocab = reading.checked(folder / a.RECIPE / "tokenizer.model", a.base.published.VOCAB_PIN)
    tok = sp.SentencePieceProcessor(model_file=str(vocab))
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        p = Path(temp) / "text.zst"
        with pack.zstd.open(p, "xb", level=3) as out:
            for batch in batched(groups(folder, spec), 512):
                units = chain.from_iterable(g for _, g in batch)
                texts = iter(tok.decode([(x % MARK).tolist() for x in units], num_threads=3))
                for meta, g in batch:
                    meta["examples"] = [next(texts) for _ in g]
                    out.write(json.dumps(meta, ensure_ascii=False).encode() + b"\n")
        os.link(p, dest)
    print("export verified", local.file_hash(dest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    export(args.folder, args.dest)
