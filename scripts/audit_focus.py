# SPDX-License-Identifier: Apache-2.0
"""Check the actual rank exchange and report repeated text without exposing passages."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import bench_8gpu as gpu

from mindseed import local


def changed(a, b, counts, *, allow_multiple=False):
    """Identify full changed examples independently from the builder's edit map."""
    if not np.array_equal(a[:, :, 0], b[:, :, 0]):
        raise ValueError("previous token drift")
    a, b = (x[:, :, 1:].reshape(-1, x.shape[-1] - 1) for x in (a, b))
    if not np.array_equal(a >= gpu.VOCAB, b >= gpu.VOCAB):
        raise ValueError("weight drift")
    for i in np.flatnonzero(np.any(a != b, axis=1)):
        src, dst = a[i], b[i]
        n = int(counts.flat[i])
        stop = 0
        for j in np.flatnonzero(src != dst):
            if j < stop:
                continue
            starts = np.flatnonzero(src[:j] == 1)
            ends = np.flatnonzero(src[j:n] == 2)
            if not starts.size or not ends.size:
                raise ValueError("outside a whole record")
            start = starts[-1]
            stop = j + ends[0] + 1
            replacement = dst[start:stop]
            pieces = [replacement]
            if allow_multiple:
                seams = np.flatnonzero((replacement[:-1] == 2) & (replacement[1:] == 1))
                if len(seams) in (1, 2):
                    pieces = np.split(replacement, seams + 1)
            for record in (src[start:stop], *pieces):
                if (
                    len(record) < 3
                    or record[0] != 1
                    or record[-1] != 2
                    or np.any(record[1:-1] < 3)
                    or np.any(record >= gpu.VOCAB)
                ):
                    raise ValueError("changed boundary or marked token")
            yield src[start:stop], dst[start:stop]


def redundancy(stream):
    """Exact, disjoint 16-token blocks aligned at the start of each document body."""
    blocks = np.frombuffer(stream, dtype="V32")
    _, counts = np.unique(blocks, return_counts=True)
    return {
        "blocks": len(blocks),
        "distinct": len(counts),
        "repeat_occurrences": len(blocks) - len(counts),
        "most_common_count": int(counts.max()),
    }


def audit(cache, export=None):
    root = cache / "focus1b/build"
    spec = json.loads((root / "inputs.json").read_bytes())
    pinned = Path(__file__).resolve().parents[1] / "data/focus1b/inputs.json"
    if spec != json.loads(pinned.read_bytes()):
        raise ValueError("unexpected Focus manifest")
    if export is not None:
        import sentencepiece as sp
        from focus_passages import d, fetch

        d.reading.checked(fetch.MANIFEST, spec["sources"])
        shards = fetch.entries()
        vocab = d.reading.checked(root / gpu.FOCUS / "tokenizer.model", d.published.VOCAB_PIN)
        tok = sp.SentencePieceProcessor(model_file=str(vocab))
    ledger = root / "exchange.tsv"
    if local.file_hash(ledger) != spec["ledger_sha256"]:
        raise ValueError("ledger digest mismatch")
    edits = {}
    with ledger.open(encoding="ascii") as f:
        for line in f:
            _, shard, row, n, old, new = line.split()
            edits[old] = (int(n), new, int(shard), int(row))
    if len(edits) != spec["records"]:
        raise ValueError("repeated or missing ledger entry")
    streams = bytearray(), bytearray()
    stats = Counter()
    for i in range(gpu.GPUS):
        (src, counts), (dst, valid) = [
            gpu.stage_cached(folder / recipe, {"root": gpu.public_root(recipe)}, i, gpu.STEPS)
            for folder, recipe in ((cache / "boundary1b/build", gpu.BOUNDARY), (root, gpu.FOCUS))
        ]
        if not np.array_equal(counts, valid):
            raise ValueError("changed valid targets")
        stats["targets"] += int(counts.sum())
        stats["marked"] += int(np.count_nonzero(dst[:, :, 1:] >= gpu.VOCAB))
        for before, after in changed(src, dst, counts):
            key = hashlib.sha256(before).hexdigest()
            entry = edits.pop(key, None)
            if not entry or entry[:2] != (len(after), hashlib.sha256(after).hexdigest()):
                raise ValueError("unaccounted replacement")
            if export is not None:
                lesson = {
                    "shard": shards[entry[2]]["path"],
                    "row": entry[3],
                    "targets": entry[0],
                    "text": tok.decode(after.tolist()),
                }
                export.write(json.dumps(lesson, ensure_ascii=False) + "\n")
            stats["records"] += 1
            stats["replacement_targets"] += len(after)
            stats["changed_ids"] += int(np.count_nonzero(before != after))
            for buf, doc in zip(streams, (before, after), strict=True):
                buf.extend(doc[1 : 1 + (len(doc) - 2) // 16 * 16].tobytes())
    if edits or stats["targets"] != gpu.BUDGET or stats["marked"] != spec["run"]["marked"]:
        raise ValueError("incomplete audit")
    return {
        **stats,
        "before": redundancy(streams[0]),
        "after": redundancy(streams[1]),
        "rank_sha256": spec["run"]["sha256"],
    }


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--export", type=Path, help="new local JSONL of decoded replacements")
    args = parser.parse_args()
    if args.export:
        with tempfile.TemporaryDirectory(dir=args.export.parent) as tmp:
            draft = Path(tmp) / "lessons.jsonl"
            with draft.open("x", encoding="utf-8", newline="\n") as output:
                result = audit(args.cache, output)
            os.link(draft, args.export)
    else:
        result = audit(args.cache)
    print(json.dumps(result, indent=2))
