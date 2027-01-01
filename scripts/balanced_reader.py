# SPDX-License-Identifier: Apache-2.0
"""Rebuild a single billion-target reader + science trial from pinned public caches."""

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import sentencepiece as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_8gpu as gpu
import prepare_reasoning as sources
import published_billion as published
import reading_billion as reading
import short_reader

from mindseed import local, pack

FINEWEB = "ebeafcddfc029d110cd085b00d5874fc50affc59afaab32f9211bee8e7f4e067"
DENSE = json.loads(short_reader.DENSE.read_bytes())
SYNTH = json.loads((published.META / "published-billion/inputs.json").read_bytes())["supplement"]
WIDTH = gpu.LENGTH


def eligible(context, question, answer):
    a = " ".join(sources.words(answer))
    return (
        1 <= len(a.split()) <= 6
        and a not in ("yes", "no")
        and f" {a} " in " " + " ".join(sources.words(context)) + " "
        and f" {a} " not in " " + " ".join(sources.words(question)) + " "
    )


def more_qa(args, tok):
    """Walk the WSP100 source order; exclude its exact records and normalized questions."""
    held = sources.exclusions(args.dev, args.arc)
    prior = json.loads((published.META / "wsp100/reading.json").read_bytes())
    seen, questions = set(), set()
    report = {}
    with (args.out / "extra-qa.u16").open("xb") as output:
        for kind in ("ropes", "drop", "hotpot"):
            stats = Counter()
            examples = sources.unique_examples(args.original, kind, held, seen, stats)
            emitted = sources.encoded(tok, examples, kind, stats)
            previous = np.memmap(
                reading.checked(args.mixed / (kind + ".u16"), prior[kind]["sha256"]),
                dtype="<u2",
                mode="r",
            )
            used = previous[previous != 65535]
            records = np.split(used, np.flatnonzero(used == 1)[1:])
            known = {hashlib.sha256(row).digest() for row in records}

            def split(ids):
                end = int(np.argmax(ids >= gpu.VOCAB))
                prompt = tok.decode(ids[:end].tolist())
                context, sep, question = prompt.rpartition("Question:")
                if not sep:
                    raise ValueError("expected passage + question")
                answer = tok.decode((ids[end:] % gpu.VOCAB).tolist())
                return context, question.removesuffix("Answer:"), answer

            for row in records:
                questions.add(tuple(sources.words(split(row)[1])))
            for ids in emitted:
                if hashlib.sha256(ids).digest() in known:
                    stats["already_used"] += 1
                    continue
                context, question, answer = split(ids)
                key = tuple(sources.words(question))
                if key in questions or not eligible(context, question, answer):
                    stats["not_selected"] += 1
                    continue
                questions.add(key)
                stats["records"] += 1
                stats["tokens"] += len(ids)
                output.write(len(ids).to_bytes(2, "little"))
                output.write(ids.tobytes())
            if stats["already_used"] != prior[kind]["records"]:
                raise ValueError("could not match prior records")
            report[kind] = dict(stats)
            print(kind, report[kind], flush=True)
    pack.atomic(
        args.out / "extra-qa.json",
        pack.canonical({"sources": report, "sha256": local.file_hash(args.out / "extra-qa.u16")}),
    )


# Subject and exposition anchors are independent of any test prompt or answer.
SCIENCE = [
    "energy",
    "electricity",
    "gravity",
    "force",
    "pressure",
    "temperature",
    "heat",
    "light",
    "magnet",
    "motion",
    "chemical",
    "physical",
    "reaction",
    "mass",
    "density",
    "matter",
    "particles",
    "electron",
    "atoms",
    "elements",
    "molecule",
    "plant",
    "plants",
    "species",
    "climate",
    "weather",
    "atmosphere",
    "earth",
    "solar",
    "ocean",
    "environment",
    "ecosystem",
    "soil",
    "rock",
    "planet",
    "biology",
    "cells",
    "organism",
    "living",
    "oxygen",
    "water",
    "carbon",
    "gas",
    "liquid",
    "solid",
    "material",
    "minerals",
    "hydrogen",
    "organisms",
    "science",
    "experiment",
    "observations",
    "evidence",
    "friction",
    "air",
    "sound",
    "waves",
    "surface",
    "sunlight",
    "absorption",
    "vapor",
    "evaporation",
    "changes",
    "cycle",
]
EXPLAIN = [
    "because",
    "therefore",
    "process",
    "causes",
    "results",
    "cause",
    "example",
    "means",
    "whereas",
    "however",
    "explained",
    "result",
    "effect",
    "increases",
    "different",
    "during",
    "difference",
    "between",
    "why",
    "called",
    "happens",
    "understand",
    "compare",
    "explains",
    "following",
    "measured",
    "change",
    "important",
]


def score_documents(stream, tok):
    """Score complete source docs with bounded credit per distinct vocabulary anchor."""
    starts = np.flatnonzero(stream == 1)
    ends = np.flatnonzero(stream == 2)
    if not np.array_equal(ends + 1, starts[1:]) or starts[0] != 0:
        raise ValueError("unexpected background boundaries")
    starts = starts[:-1]
    lengths = ends - starts + 1
    # Count distinct anchors using two 64-bit masks. Group repeated mentions only once.
    tables = []
    for terms in (SCIENCE, EXPLAIN):
        lookup = np.zeros(gpu.VOCAB, dtype=np.uint64)
        anchors = {ids[0] for word in terms if len(ids := tok.encode(word)) == 1}
        if len(anchors) > 64:
            raise ValueError("too many anchor tokens")
        for bit, token in enumerate(sorted(anchors)):
            lookup[token] = 1 << bit
        tables.append(lookup)
    noisy = np.zeros(gpu.VOCAB, dtype=np.uint8)
    for i in range(gpu.VOCAB):
        piece = tok.id_to_piece(i).lstrip(chr(9601))
        noisy[i] = int(
            i == tok.unk_id() or piece in {"http", "www", "@", "html", "https", "|", "_", "{", "}"}
        )
    ratings = np.zeros(len(starts), dtype=np.int16)
    rng = np.random.default_rng(8801)
    for i in range(0, len(starts), 4096):
        j = min(i + 4096, len(starts))
        section = stream[starts[i] : ends[j - 1] + 1]
        idx = starts[i:j] - starts[i]
        features = []
        for table in tables:
            flags = np.bitwise_or.reduceat(table[section], idx)
            features.append(np.bitwise_count(flags).astype("i4"))
        subject, explain = features
        noise = np.add.reduceat(noisy[section], idx).astype("i4")
        sizes = lengths[i:j]
        same = np.add.reduceat((section == np.roll(section, 1)), idx)
        score = (
            4 * np.minimum(6, subject)
            + 3 * np.minimum(6, explain)
            - np.minimum(noise, 12)
            + rng.integers(0, 19, size=len(idx))
        )
        valid = (sizes >= 160) & (sizes <= 2048) & (100 * noise < sizes) & (25 * same < sizes)
        ratings[i:j] = np.where(valid, score, -100)
    return starts, lengths, ratings


def background(path, pin, out, tok, quota, seen):
    stream = np.memmap(reading.checked(path, pin), dtype="<u2", mode="r")
    starts, lengths, ratings = score_documents(stream, tok)
    chosen = []
    left = quota
    # Keep the top-ranked unique leads. Swap a final record to hit the exact quota.
    for index in np.argsort(-ratings, kind="stable"):
        if ratings[index] < -20:
            break
        start, n = int(starts[index]), int(lengths[index])
        head = stream[start : start + 40].tobytes()
        if head in seen:
            continue
        seen.add(head)
        if n <= left:
            chosen.append((start, n))
            left -= n
        elif left < 2048:
            for i in range(len(chosen) - 1, max(-1, len(chosen) - 4097), -1):
                if n - chosen[i][1] == left:
                    chosen[i] = (start, n)
                    left = 0
                    break
        if not left:
            break
    if left:
        raise ValueError(f"not enough quality documents: missing {left}")
    np.random.default_rng(2718).shuffle(chosen)
    with out.open("xb") as f:
        for start, n in chosen:
            f.write(stream[start : start + n].tobytes())
    return {"records": len(chosen), "tokens": quota, "sha256": local.file_hash(out)}


def select(args, tok):
    extra = json.loads((args.out / "extra-qa.json").read_bytes())
    new = sum(v.get("tokens", 0) for v in extra["sources"].values())
    quota = gpu.BUDGET - DENSE["targets"] - SYNTH["synth_counts"]["tokens"] - new
    report, seen = {}, set()
    for name, pin, n in [
        ("fineweb-edu-dedup", FINEWEB, 425_000_000),
        ("cosmopedia-v2", reading.COSMO, quota - 425_000_000),
    ]:
        report[name] = background(
            args.text / (name + ".u16"), pin, args.out / (name + ".u16"), tok, n, seen
        )
        print(name, report[name], flush=True)
    pack.atomic(args.out / "selection.json", pack.canonical(report))


def arrange(stream, slots, seed):
    """Bias reader examples to later steps while keeping every task in the main run."""
    rng = np.random.default_rng(seed)
    indexed = list(short_reader.bins(stream))
    rng.shuffle(indexed)
    qa, other = [], []
    for group in indexed:
        (qa if any(doc[-1] >= gpu.VOCAB for doc in group) else other).append(group)
    boundary = 3 * slots // 5
    cut = 9 * len(qa) // 20
    early = rng.permutation(boundary)
    late = boundary + rng.permutation(slots - boundary)
    for i, group in zip(early[:cut], qa[:cut], strict=True):
        yield i, group
    n = len(qa) - cut
    for i, group in zip(late[:n], qa[cut:], strict=True):
        yield i, group
    remaining = np.concatenate((early[cut:], late[n:]))
    rng.shuffle(remaining)
    yield from zip(remaining[: len(other)], other, strict=True)


def assemble(args):
    out = args.out
    extra = json.loads((out / "extra-qa.json").read_bytes())
    selection = json.loads((out / "selection.json").read_bytes())
    framed = np.concatenate(
        [
            np.memmap(reading.checked(file, sha), dtype="<u2", mode="r")
            for file, sha in [
                (args.published / "dense/records.u16", DENSE["sha256"]),
                (out / "extra-qa.u16", extra["sha256"]),
                (args.published / "synth.u16", SYNTH["synth"]),
            ]
        ]
    )
    prose = []
    for name in ("fineweb-edu-dedup", "cosmopedia-v2"):
        file = reading.checked(out / (name + ".u16"), selection[name]["sha256"])
        raw = np.memmap(file, dtype="<u2", mode="r")
        prose.extend(np.split(raw, np.flatnonzero(raw == 1)[1:]))
    details = pack_rows(out / "format-balanced1b", args.mixed, framed, prose)
    pack.atomic(
        out / "inputs.json",
        pack.canonical(
            {
                "extra_qa": extra,
                "background": selection,
                "dense": DENSE["sha256"],
                "synth": SYNTH["synth"],
                **details,
            }
        ),
    )


def pack_rows(dest, original, framed, prose):
    """Use the same schedule, masking, overlap checks and rank format across mixes."""
    size = gpu.STEPS * gpu.GPUS * gpu.ROWS
    full, tail = divmod(gpu.BUDGET, WIDTH)
    packed = np.zeros((size, WIDTH + 1), dtype="<u2")
    tokens = packed[:, 1:]
    valid = np.clip(gpu.BUDGET - np.arange(size) * WIDTH, 0, WIDTH).astype("<i4")
    tokens[:full] = 65535
    tokens[full, :tail] = 65535
    docs = set()
    for i, group in arrange(framed, full, 2027):
        start = 0
        for record in group:
            digest = hashlib.sha256(record % gpu.VOCAB).digest()
            if digest in docs:
                raise ValueError("duplicate exercise")
            docs.add(digest)
            tokens[i, start : start + len(record)] = record
            start += len(record)
    # Keep each reader example intact. Stream background into the unused targets,
    # shuffling whole documents across both sources before taking the stream.
    np.random.default_rng(2028).shuffle(prose)
    # Fill small holes and whole rows in one pass without a multi-GB boolean index.
    background = np.concatenate(prose)
    cursor = 0
    for start in range(0, full + 1, 4096):
        chunk = tokens[start : start + 4096]
        free = chunk == 65535
        count = int(free.sum())
        chunk[free] = background[cursor : cursor + count]
        cursor += count
    if cursor != len(background):
        raise ValueError("incorrect amount of background")
    packed[1 : full + 1, 0] = tokens[:full, -1]
    shaped = packed.reshape(gpu.STEPS, gpu.GPUS, gpu.ROWS, WIDTH + 1)
    counts = valid.reshape(gpu.STEPS, gpu.GPUS, gpu.ROWS)
    run = reading.rank_files(dest, original, lambda i: (shaped[:, i], counts[:, i]))
    for i in range(gpu.GPUS):
        f = dest / f"rank-{i}.bin"
        with pack.zstd.open(dest / (f.name + ".zst"), "xb", level=2) as z:
            z.write(f.read_bytes())
    return {
        "run": run,
        "records": len(docs),
        "marked_first_60pct": int((tokens[: 3 * full // 5] >= gpu.VOCAB).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("qa", "select", "assemble"))
    for key in ("text", "mixed", "published", "original", "dev", "arc", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    tok = sp.SentencePieceProcessor(
        model_file=str(reading.checked(args.mixed / "tokenizer.model", published.VOCAB_PIN))
    )
    if args.step == "qa":
        more_qa(args, tok)
    elif args.step == "select":
        select(args, tok)
    else:
        assemble(args)


if __name__ == "__main__":
    os.umask(0o077)
    main()
