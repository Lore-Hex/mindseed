# SPDX-License-Identifier: Apache-2.0
"""Relay: preserve natural reading and teach bounded, two-search retrieval."""

import argparse
import json
import os
import random
import re
import sys
from collections import Counter
from itertools import groupby
from pathlib import Path

import numpy as np
import sentencepiece as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bridge_reader as bridge
import bridge_tasks as tasks
from bridge_lookup import span
from bridge_reader import MARK, base, prepare_reader

from mindseed import local, pack

PIN = json.loads((base.published.META / "bridge-reader/inputs.json").read_bytes())
HOTPOT = PIN["sections"]["search"]["tokens"]["hotpot"]
QUOTAS = {
    "rivals": 26_000_000,
    "direct": 8_000_000,
    "join": 12_000_000,
    "search": HOTPOT + 20_000_000,
    "neon": 40_000_000,
}
WEB = 365_000_000
BACKGROUND = {
    "fineweb-edu-dedup": WEB,
    "cosmopedia-v2": base.gpu.BUDGET - bridge.KNOWN - sum(QUOTAS.values()) - WEB,
}


def supported(question, first, second, anchor, link, answer):
    """Reject partial words, jumps unavailable to the reader, and answer leakage."""
    if not (
        span(anchor, question) and span(anchor, first) and span(link, first) and span(link, second)
    ):
        return False
    if (
        link.casefold() in question.casefold()
        or answer.casefold() in (question + " " + first).casefold()
    ):
        return False
    return bool(answer.strip() and re.search(r"(?<!\w)" + re.escape(answer) + r"(?!\w)", second))


def neon_examples(rng):
    from neon_lessons import lessons

    for row in lessons(rng):
        if supported(*row):
            for episode in tasks.episodes(*row):
                yield "generated", episode


def rivals(rows, held, rng):
    """Pair answerable SQuAD training paragraphs with competing evidence on the same topic."""
    for _, items in groupby(rows, key=lambda row: row[0].partition("] ")[0]):
        grouped = {}
        for prompt, labels in items:
            if not labels or held.matches(prompt):
                continue
            context, _, question = prompt.rpartition("\nQuestion: ")
            grouped.setdefault(context, []).append((question, labels[0]))
        vocab = {doc: set(base.sources.words(doc)) for doc in grouped}
        for document, pairs in grouped.items():
            for question, answer in pairs:
                if (
                    answer.casefold() not in document.casefold()
                    or answer.casefold() in question.casefold()
                ):
                    continue
                terms = {w for w in base.sources.words(question) if len(w) > 3}
                candidates = [
                    d for d in grouped if d != document and answer.casefold() not in d.casefold()
                ]
                if not candidates:
                    continue
                # Sample a few rivals so a single long high-overlap paragraph cannot dominate.
                candidates = rng.sample(candidates, min(6, len(candidates)))
                rival = max(candidates, key=lambda d: len(terms & vocab[d]))
                docs = [document, rival]
                rng.shuffle(docs)
                yield "squad", ("\n".join(docs) + "\nQuestion: " + question, answer)


def read_frames(data):
    cursor = 0
    while cursor < len(data):
        size = int(data[cursor])
        end = cursor + 1 + size
        if not 2 <= size <= bridge.WIDTH or end > len(data):
            raise ValueError("invalid frame")
        yield data[cursor + 1 : end]
        cursor = end


def source_frames(cache, kind):
    info = PIN["sections"][kind]
    raw = np.memmap(
        base.reading.checked(cache / "bridge-reader" / (kind + ".u16"), info["sha256"]),
        dtype="<u2",
        mode="r",
    )
    for i, ids in enumerate(read_frames(raw)):
        yield ("hotpot" if i < info["examples"].get("hotpot", 0) else "generated"), ids


def weight(rows, seed):
    """Keep every target. About one in eight generated lessons gets the 32x label mask."""
    rng = random.Random(seed)
    for source, ids in rows:
        if source == "generated" and rng.randrange(8):
            yield "plain", ids % MARK
        else:
            yield source, ids


def generate(args, kind):
    seed = 3198 + list(QUOTAS).index(kind)
    if kind in ("direct", "join", "search"):
        rows = source_frames(args.cache, kind)
    else:
        tok = sp.SentencePieceProcessor(
            model_file=str(
                base.reading.checked(
                    args.cache / "ms-50m-1b/tokenizer.model", base.published.VOCAB_PIN
                )
            )
        )
        held = base.sources.exclusions(args.cache / "dev-v2.0.json", args.arc)
        if kind == "rivals":
            lessons = rivals(
                prepare_reader.questions(args.cache / "train-v2.0.json"), held, random.Random(seed)
            )
        else:
            lessons = neon_examples(random.Random(seed))
        rows = bridge.encode(tok, lessons, held)
    path = args.out / f"{kind}.u16"
    with path.open("xb") as file:
        report = bridge.framed(weight(rows, seed + 100), QUOTAS[kind], file)
    report["sha256"] = local.file_hash(path)
    raw = np.memmap(path, dtype="<u2", mode="r")
    report["marked"] = int(np.count_nonzero(raw >= MARK))
    if kind == "search" and report["tokens"].get("hotpot") != HOTPOT:
        raise ValueError("incomplete natural title examples")
    pack.atomic(path.with_suffix(".json"), pack.canonical(report))
    print(kind, report, flush=True)


def assemble(args, *, recipe="format-relay1b", quotas=QUOTAS, shared=None, folders=None):
    previous = args.cache / "balanced-reader"
    published = args.cache / "published-billion"
    files = [
        (published / "dense/records.u16", bridge.SOURCE["dense"]),
        (published / "synth.u16", bridge.SOURCE["synth"]),
        (previous / "extra-qa.u16", bridge.SOURCE["extra_qa"]["sha256"]),
    ]
    sections = {}
    for kind, quota in quotas.items():
        if shared and kind in shared:
            folder = args.cache / (folders or {}).get(kind, "relay-reader")
            info = shared[kind]
        else:
            folder = args.out
            info = json.loads((folder / f"{kind}.json").read_bytes())
        if sum(info["tokens"].values()) != quota:
            raise ValueError("changed token quota")
        sections[kind] = info
        files.append((folder / f"{kind}.u16", info["sha256"]))
    stream = np.concatenate(
        [np.memmap(base.reading.checked(p, h), dtype="<u2", mode="r") for p, h in files]
    )
    counts = Counter()
    for doc in read_frames(stream):
        counts["tokens"] += len(doc)
        counts["marked"] += int(np.count_nonzero(doc >= MARK))
    expected = bridge.SOURCE["run"]["marked"] + sum(s["marked"] for s in sections.values())
    if (
        counts["tokens"] + sum(BACKGROUND.values()) != base.gpu.BUDGET
        or counts["marked"] != expected
        or expected >= 4_000_000
    ):
        raise ValueError("training or label budget exceeded")
    prose = []
    for name, quota in BACKGROUND.items():
        pin = bridge.SOURCE["background"][name]["sha256"]
        prose.extend(bridge.education(previous / f"{name}.u16", pin, quota))
    result = base.pack_rows(args.out / recipe, previous / "format-balanced1b", stream, prose)
    if result["run"]["marked"] != expected:
        raise ValueError("changed label count during packing")
    pack.atomic(
        args.out / "inputs.json",
        pack.canonical(
            {
                "base": bridge.SOURCE["run"]["sha256"],
                "bridge": PIN["run"]["sha256"],
                "background": BACKGROUND,
                "base_lessons": bridge.KNOWN,
                "sections": sections,
                **result,
            }
        ),
    )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["generate", "assemble", *QUOTAS])
    for name in ("cache", "arc", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)
    if args.step == "assemble":
        assemble(args)
    else:
        for name in QUOTAS if args.step == "generate" else [args.step]:
            generate(args, name)


if __name__ == "__main__":
    main()
