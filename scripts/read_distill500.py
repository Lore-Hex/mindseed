# SPDX-License-Identifier: Apache-2.0
"""Inspect or export the decoded new text locally. No server or model required."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from itertools import batched, islice
from pathlib import Path

import numpy as np
import sentencepiece as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assemble_distill500 import MARK, NEW, RECIPE, fetch, local, pack, read_frames, reading
from published_billion import VOCAB_PIN


def annotated(folder, manifest):
    path = reading.checked(folder / "lessons.u16", manifest["lessons_sha256"])
    ledger = reading.checked(folder / "sources.bin", manifest["source_ledger_sha256"])
    reading.checked(fetch.MANIFEST, manifest["sources"])
    sources = {bytes.fromhex(r["sha256"]): r["path"] for r in fetch.entries()}
    frames = iter(read_frames(np.memmap(path, mode="r", dtype="<u2")))
    with ledger.open("rb") as f:
        for name, expected in NEW.items():
            section = manifest["sections"][name]
            digest = hashlib.sha256()
            total = 0
            for _ in range(section["lessons"]):
                record = f.read(36)
                if len(record) != 36 or record[:32] not in sources:
                    raise ValueError("invalid source reference")
                digest.update(record)
                ids = next(frames, None)
                if ids is None or ids[0] != 1 or ids[-1] % MARK != 2:
                    raise ValueError("truncated lesson")
                total += len(ids)
                yield name, sources[record[:32]], int.from_bytes(record[32:], "little"), ids
            if total != expected or digest.hexdigest() != section["selection_sha256"]:
                raise ValueError("wrong selection or token budget")
        if f.read(1) or next(frames, None) is not None:
            raise ValueError("unexpected records")


def decode(folder, lesson=None):
    manifest = json.loads(pack.limited(folder / "inputs.json", 65536))
    expected = json.loads((fetch.MANIFEST.parent / "inputs.json").read_bytes())
    if manifest != expected:
        raise ValueError("unexpected distillation manifest")
    vocab = reading.checked(folder / RECIPE / "tokenizer.model", VOCAB_PIN)
    tok = sp.SentencePieceProcessor(model_file=str(vocab))
    rows = annotated(folder, manifest)
    if lesson is not None:
        rows = islice(rows, lesson, lesson + 1)
    for batch in batched(rows, 512):
        texts = tok.decode([(ids % MARK).tolist() for *_, ids in batch], num_threads=3)
        for (name, path, row, ids), text in zip(batch, texts, strict=True):
            yield {"kind": name, "shard": path, "row": row, "targets": len(ids), "text": text}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--export", type=Path, help="new local JSONL.zst file")
    mode.add_argument("--lesson", type=int, help="zero-based record index")
    args = parser.parse_args()
    os.umask(0o077)
    if args.export is not None:
        with tempfile.TemporaryDirectory(dir=args.export.parent) as temp:
            staged = Path(temp) / "lessons.zst"
            with pack.zstd.open(staged, "xb", level=3) as output:
                for row in decode(args.folder):
                    output.write(json.dumps(row, ensure_ascii=False).encode() + b"\n")
            os.link(staged, args.export)
        print("export complete", local.file_hash(args.export))
    else:
        if args.lesson < 0:
            parser.error("use a nonnegative lesson index")
        for row in decode(args.folder, args.lesson):
            print(json.dumps(row, indent=2))
            return
        parser.error("lesson index outside this selection")


if __name__ == "__main__":
    main()
