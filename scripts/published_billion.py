# SPDX-License-Identifier: Apache-2.0
"""Matched one-billion-token trials from public corpora only, with no model downloads."""

import argparse
import hashlib
import itertools
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import sentencepiece as sp

sys.path[:0] = [
    str(Path(__file__).resolve().parent),
    str(Path(__file__).resolve().parents[1] / "src"),
]
import audit_synth
import bench_8gpu as gpu
import fresh_text
import reading_billion as reading

from mindseed import local, pack

WIDTH = gpu.LENGTH
META = Path(__file__).resolve().parents[1] / "data"
VOCAB_PIN = "d9d35abcb67b846e741175959992370c06696bae9c0cd1378f8f3c8e15d81c98"
SYNTH_IDS = "9d51e2558ded1e74f9ad99e4c9f4bf630b03f2e1b7740420b6c330619680a0fd"


def prepare(args):
    tok = sp.SentencePieceProcessor(
        model_file=str(reading.checked(args.cache / "ms-50m-1b/tokenizer.model", VOCAB_PIN))
    )
    held = fresh_text.exclusions(args.cache / "dev-v2.0.json", args.arc)
    stats, sources = Counter(), Counter()
    ids = hashlib.sha256()
    dest = args.out / "synth.u16"
    # Long SYNTH answers are ordinary language targets. Only the fixed reader tasks
    # have the 32x short-answer loss flag in all three runs.
    stream = audit_synth.candidates(args.pairs / "synth_001.parquet", tok, held, stats)
    with dest.open("xb") as f:
        for batch in itertools.batched(stream, 512):
            q, a = zip(*(row[1] for row in batch), strict=True)
            heads = tok.encode(list(q), add_bos=True, num_threads=4)
            tails = tok.encode(list(a), add_eos=True, num_threads=4)
            for (meta, _, n), head, tail in zip(batch, heads, tails, strict=True):
                if len(head) + len(tail) != n or n > WIDTH:
                    raise ValueError("changed SYNTH record")
                ids.update((meta["synth_id"] + "\n").encode())
                sources[meta["exercise"]] += n
                f.write(np.asarray([n, *head, *tail], dtype="<u2"))
    if ids.hexdigest() != SYNTH_IDS or stats["tokens"] != 57_193_690:
        raise ValueError("selection mismatch")
    print("SYNTH", dict(stats), flush=True)

    # The 600M fresh_text stream excludes this earlier shard by document digest.
    name = "cosmopedia-v2.parquet"
    seen = set()
    remaining = 140_000_000
    extra = args.out / "extra.u16"
    with extra.open("xb") as f:
        for batch in fresh_text.batches(args.cache / name, fresh_text.PREVIOUS[name], 0):
            texts = []
            for value in batch:
                doc = (value or "").strip()
                if not 200 <= len(doc) <= 500_000 or "\0" in doc:
                    continue
                digest = fresh_text.digest(doc)
                if digest[0] < 4 or digest in seen or held.matches(doc):
                    continue
                seen.add(digest)
                texts.append(doc)
            if texts:
                encoded = tok.encode(
                    texts, add_bos=True, add_eos=True, num_threads=6, return_type="numpy"
                )
                buf = np.concatenate(encoded)[:remaining].astype("<u2")
                f.write(buf)
                remaining -= len(buf)
                if not remaining:
                    break
    if remaining:
        raise ValueError("short source")
    report = {
        "synth": local.file_hash(dest),
        "extra": local.file_hash(extra),
        "synth_counts": dict(stats),
        "tokens_by_task": dict(sources),
        "source_ids": ids.hexdigest(),
    }
    pack.atomic(args.out / "sources.json", pack.canonical(report))
    print(report, flush=True)


def replace_lesson_rows(data, start, encoded):
    # Replace only the occupied targets. No truncation, no change to QA or its weights.
    cursor = 0
    row = start
    used = 0
    targets = 0
    while cursor < len(encoded):
        n = int(encoded[cursor])
        if n < 1 or n > WIDTH or cursor + 1 + n > len(encoded):
            raise ValueError("bad lesson length")
        if used + n > WIDTH:
            row += 1
            used = 0
        ids = encoded[cursor + 1 : cursor + 1 + n]
        if ids[0] != 1 or ids[-1] != 2 or ids.max() >= gpu.VOCAB:
            raise ValueError("invalid lesson")
        data[row, used : used + n] = ids
        targets += n
        used += n
        cursor += 1 + n
    return targets


def build(args):
    import shutil
    import tempfile

    pair_meta = json.loads((META / "reading-billion/inputs.json").read_bytes())["pairs"]
    fixed = json.loads((META / "wsp100/reading.json").read_bytes())
    new = json.loads((args.out / "sources.json").read_bytes())
    if new["source_ids"] != SYNTH_IDS:
        raise ValueError("wrong SYNTH selection")
    reading.checked(args.mixed / "tokenizer.model", VOCAB_PIN)
    stats = Counter()
    slots = np.zeros((gpu.STEPS * gpu.GPUS * gpu.ROWS, WIDTH + 1), dtype="<u2")
    data = slots[:, 1:]
    full, tail = divmod(gpu.BUDGET, WIDTH)
    start = 0
    for name in ("squad", "ropes", "hotpot", "drop"):
        path = reading.checked(args.mixed / (name + ".u16"), fixed[name]["sha256"])
        rows = np.memmap(path, mode="r", dtype="<u2").reshape(-1, WIDTH)
        data[start : start + len(rows)] = rows
        start += len(rows)
        stats[name] = int(np.count_nonzero(rows != 65535))
    natural = sum(stats.values())
    extra = np.memmap(reading.checked(args.out / "extra.u16", new["extra"]), mode="r", dtype="<u2")
    books = reading.checked(args.text / "cosmopedia-v2.u16", reading.COSMO)
    remaining = gpu.BUDGET - natural - pair_meta["tokens"]
    gap = data[:start] == 65535
    n = int(gap.sum())
    data[:start][gap] = extra[:n]
    data[start:full] = np.concatenate(
        [
            np.memmap(books, mode="r", dtype="<u2"),
            extra[n : remaining - 600_000_000],
            np.zeros(pair_meta["tokens"] - tail, dtype="<u2"),
        ]
    ).reshape(-1, WIDTH)
    first, offset = divmod(gpu.BUDGET - pair_meta["tokens"], WIDTH)
    reserve = iter(extra[-1000 * WIDTH :].reshape(-1, WIDTH))
    replaced = 0
    for doc in data[start:first]:
        if len(set(doc[:32])) <= 8 and len(set(doc)) <= 8:
            doc[:] = next(reserve)
            replaced += 1
    counts = (
        np.clip(gpu.BUDGET - np.arange(len(slots)) * WIDTH, 0, WIDTH)
        .astype("<i4")
        .reshape(gpu.STEPS, 8, gpu.ROWS)
    )
    order = np.arange(len(slots))
    np.random.default_rng(1729).shuffle(order[:full])

    def get(rank):
        return slots[order.reshape(gpu.STEPS, 8, gpu.ROWS)[:, rank]], counts[:, rank]

    report = []
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        previous = None
        for i, recipe in enumerate(gpu.PUBLISHED_RUNS):
            kind = "original" if i == 0 else "rewrite"
            prose = np.memmap(
                reading.checked(args.pairs / (kind + ".u16"), pair_meta[kind]),
                mode="r",
                dtype="<u2",
            )
            left = WIDTH - offset
            data[first, offset:] = prose[:left]
            data[first + 1 : full] = prose[left:-tail].reshape(-1, WIDTH)
            data[full, :tail] = prose[-tail:]
            synth = 0
            if i == 2:
                raw = reading.checked(args.out / "synth.u16", new["synth"])
                synth = replace_lesson_rows(
                    data[:first], start, np.memmap(raw, mode="r", dtype="<u2")
                )
                if synth != 57_193_690:
                    raise ValueError("wrong SYNTH token count")
            slots[1 : full + 1, 0] = data[:full, -1]
            current = Path(tmp) / recipe
            totals = {**stats, kind: len(prose), "cosmopedia": remaining - synth, "synth": synth}
            if sum(totals.values()) != gpu.BUDGET:
                raise ValueError("budget")
            info = reading.rank_files(current, args.mixed, get)
            if info["marked"] != sum(fixed[key]["weighted"] for key in stats):
                raise ValueError("QA marker count")
            info.update(sources=totals, replacements=replaced)
            report.append(info)
            dest = args.out / recipe
            dest.mkdir(mode=0o700)
            for name in ("tokenizer.model", "ranks.json", "mix.json", "heldout.u16"):
                shutil.copyfile(current / name, dest / name)
            # Persist only compressed differences from the preceding training input.
            for rank in range(8):
                f = f"rank-{rank}.bin"
                delta = np.fromfile(current / f, "u1")
                if previous is not None:
                    delta ^= np.memmap(previous / f, mode="r", dtype="u1")
                with pack.zstd.open(dest / (f + ".zst"), "xb", level=2) as fp:
                    fp.write(delta)
                del delta
            if previous is not None:
                shutil.rmtree(previous)
            previous = current
    pack.atomic(args.out / "inputs.json", pack.canonical(report))


def decode_rank(path, previous, expected, rows):
    # The later two archives contain bytewise differences, not standalone streams.
    size = rows * (4 + 2 * (WIDTH + 1))
    with pack.zstd.open(path, "rb") as stream:
        data = np.frombuffer(stream.read(size + 1), dtype="u1")
    if len(data) != size:
        raise ValueError("wrong rank size")
    if previous is not None:
        data = np.bitwise_xor(data, previous)
        if not np.array_equal(previous[: 4 * rows], data[: 4 * rows]):
            raise ValueError("different valid lengths")
        old = previous[4 * rows :].view("<u2")
        new = data[4 * rows :].view("<u2")
        if not np.array_equal(
            np.where(new >= gpu.VOCAB, new, 0), np.where(old >= gpu.VOCAB, old, 0)
        ):
            raise ValueError("different weighted answer tokens or positions")
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("unverified rank")
    return data


def replay(folder, *, unpack=False):
    digests = {}
    for name in gpu.PUBLISHED_RUNS:
        manifest = reading.checked(folder / name / "ranks.json", gpu.PUBLIC_RANKS[name])
        digests[name] = json.loads(manifest.read_bytes())
    for rank in range(gpu.GPUS):
        previous = None
        for name in gpu.PUBLISHED_RUNS:
            path = folder / name / f"rank-{rank}.bin.zst"
            previous = decode_rank(path, previous, digests[name][rank], gpu.STEPS * gpu.ROWS)
            if unpack:
                with path.with_suffix("").open("xb") as out:
                    out.write(previous)
        print("verified all three streams for rank", rank, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for command in ("prepare", "build"):
        sub = actions.add_parser(command)
        for field in ("out", "cache", "text", "mixed", "pairs", "arc"):
            sub.add_argument(field, type=Path)
    for command in ("verify", "unpack"):
        actions.add_parser(command).add_argument("out", type=Path)
    args = parser.parse_args()
    if args.action in ("verify", "unpack"):
        replay(args.out, unpack=args.action == "unpack")
    else:
        (prepare if args.action == "prepare" else build)(args)


if __name__ == "__main__":
    os.umask(0o077)
    main()
