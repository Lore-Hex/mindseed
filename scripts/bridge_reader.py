# SPDX-License-Identifier: Apache-2.0
"""Build the MS-100M 40/20/20/15/5 experiment from the Balanced reader inputs."""

import argparse
import hashlib
import json
import os
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import batched
from pathlib import Path

import numpy as np
import sentencepiece as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import balanced_reader as base
import bridge_tasks as tasks
import prepare_reader

from mindseed import local, pack

SOURCE = json.loads((base.published.META / "balanced-reader/inputs.json").read_bytes())
PROSE = 96_230_104  # Unmarked FinePhrase lessons in the mixed dense file.
NEGATIVES = 2_020_806  # Already in the dense SQuAD records; verify before reuse.
KNOWN = (
    base.DENSE["targets"]
    + base.SYNTH["synth_counts"]["tokens"]
    + sum(v.get("tokens", 0) for v in SOURCE["extra_qa"]["sources"].values())
)
READING = KNOWN - PROSE - NEGATIVES
BUDGET = {
    "direct": 200_000_000 - READING,
    "join": 200_000_000,
    "search": 150_000_000,
    "missing": 50_000_000 - NEGATIVES,
}
WIDTH, MARK = base.WIDTH, base.gpu.VOCAB


def prior_negatives(cache, tok):
    file = base.reading.checked(cache / "published-billion/dense/records.u16", SOURCE["dense"])
    raw = np.memmap(file, dtype="<u2", mode="r")
    label = np.array(tok.encode("Not stated.", add_eos=True)) + MARK
    i, total = 0, 0
    seen = set()
    while i < len(raw):
        end = i + 1 + int(raw[i])
        if np.array_equal(raw[end - len(label) : end], label):
            seen.add(hashlib.sha256(raw[i + 1 : end - len(label)]).digest())
            total += end - i - 1
        i = end
    if total != NEGATIVES:
        raise ValueError("changed baseline negatives")
    return seen


def examples(args, kind, held, tok):
    if kind == "missing":
        used = prior_negatives(args.cache, tok)
        for question, answers in prepare_reader.questions(args.cache / "train-v2.0.json"):
            if not answers and not held.matches(question):
                prefix = np.asarray(tok.encode(question, add_bos=True), dtype="<u2")
                if hashlib.sha256(prefix).digest() not in used:
                    yield "squad", (question, "Not stated.")
    if kind == "search":
        for row in base.sources.rows(args.original, "hotpot"):
            lesson = list(tasks.hotpot(row))
            if lesson and not held.matches(lesson[-1][0]):
                for example in lesson:
                    yield "hotpot", example
    rng = random.Random(9277 + list(BUDGET).index(kind))
    for pair in tasks.examples(rng, kind):
        yield "generated", pair


def encode(tok, stream, held):
    seen = set()
    for records in batched(stream, 2048):
        unique = []
        for source, (context, label) in records:
            key = hashlib.sha256(context.encode()).digest()
            if key in seen or (source == "generated" and held.matches(context)):
                continue
            seen.add(key)
            unique.append((source, context, label))
        if not unique:
            continue
        sources, questions, answers = zip(*unique, strict=True)
        x = tok.encode(list(questions), add_bos=True, num_threads=3)
        y = tok.encode(list(answers), add_eos=True, num_threads=3)
        for source, prefix, answer in zip(sources, x, y, strict=True):
            if len(prefix) + len(answer) <= WIDTH and 2 <= len(answer) <= 16:
                ids = np.asarray(prefix + answer, dtype="<u2")
                ids[len(prefix) :] += MARK
                yield source, ids


def framed(records, quota, output):
    """Reserve a small tail to swap one complete example for exact token counts."""
    left, tail, counts, sizes = quota, [], Counter(), Counter()

    def write(source, ids):
        output.write(len(ids).to_bytes(2, "little"))
        output.write(ids.tobytes())
        counts[source] += 1
        sizes[source] += len(ids)

    tries = 0
    for source, ids in records:
        n = len(ids)
        if left > 4096:
            write(source, ids)
            left -= n
            continue
        tries += 1
        if tries > 100_000:
            raise ValueError("could not complete quota")
        if n <= left:
            tail.append((source, ids))
            left -= n
        else:
            for i, (_, old) in enumerate(tail):
                if len(old) + left == n:
                    tail[i] = source, ids
                    left = 0
                    break
        if not left:
            break
    if left:
        raise ValueError("insufficient examples")
    for source, ids in tail:
        write(source, ids)
    return {"examples": dict(counts), "tokens": dict(sizes)}


def generate(args, kind):
    tok = sp.SentencePieceProcessor(
        model_file=str(
            base.reading.checked(args.cache / "ms-50m-1b/tokenizer.model", base.published.VOCAB_PIN)
        )
    )
    held = base.sources.exclusions(args.cache / "dev-v2.0.json", args.arc)
    path = args.out / (kind + ".u16")
    with path.open("xb") as file:
        rows = encode(tok, examples(args, kind, held, tok), held)
        report = framed(rows, BUDGET[kind], file)
    report["sha256"] = local.file_hash(path)
    pack.atomic(path.with_suffix(".json"), pack.canonical(report))
    print(kind, report, flush=True)


def education(path, pin, quota):
    """Sample complete docs from the shuffled Balanced science streams."""
    raw = np.memmap(base.reading.checked(path, pin), dtype="<u2", mode="r")
    starts = np.flatnonzero(raw == 1)
    docs = []
    left = quota
    for start, end in zip(starts, [*starts[1:], len(raw)], strict=True):
        doc = raw[start:end]
        if doc[-1] != 2:
            raise ValueError("broken document")
        if len(doc) <= left:
            docs.append(doc)
            left -= len(doc)
        else:
            for i in range(len(docs) - 1, max(-1, len(docs) - 4097), -1):
                if len(docs[i]) + left == len(doc):
                    docs[i] = doc
                    left = 0
                    break
        if not left:
            return docs
    raise ValueError("insufficient prose")


def assemble(args):
    previous = args.cache / "balanced-reader"
    published = args.cache / "published-billion"
    sections = {}
    files = [
        (published / "dense/records.u16", SOURCE["dense"]),
        (published / "synth.u16", SOURCE["synth"]),
        (previous / "extra-qa.u16", SOURCE["extra_qa"]["sha256"]),
    ]
    for name, quota in BUDGET.items():
        info = json.loads((args.out / (name + ".json")).read_bytes())
        if sum(info["tokens"].values()) != quota:
            raise ValueError("changed lesson quota")
        sections[name] = info
        files.append((args.out / (name + ".u16"), info["sha256"]))
    stream = np.concatenate(
        [np.memmap(base.reading.checked(path, pin), dtype="<u2", mode="r") for path, pin in files]
    )
    prose = []
    quotas = {"fineweb-edu-dedup": 165_000_000, "cosmopedia-v2": 235_000_000 - PROSE}
    for name, quota in quotas.items():
        pin = SOURCE["background"][name]["sha256"]
        prose.extend(education(previous / (name + ".u16"), pin, quota))
    result = base.pack_rows(
        args.out / "format-bridge1b", previous / "format-balanced1b", stream, prose
    )
    pack.atomic(
        args.out / "inputs.json",
        pack.canonical(
            {
                "base": SOURCE["run"]["sha256"],
                "education": {**quotas, "finephrase": PROSE},
                "existing_reading": READING,
                "existing_missing": NEGATIVES,
                "sections": sections,
                **result,
            }
        ),
    )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["generate", "assemble", *BUDGET])
    for arg in ("cache", "original", "arc", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)
    if args.step == "generate":
        with ProcessPoolExecutor(max_workers=4) as pool:
            jobs = [pool.submit(generate, args, name) for name in BUDGET]
            for job in jobs:
                job.result()
    elif args.step == "assemble":
        assemble(args)
    else:
        generate(args, args.step)


if __name__ == "__main__":
    main()
