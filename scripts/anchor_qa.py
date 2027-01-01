# SPDX-License-Identifier: Apache-2.0
"""Answerable spans, counterexamples and absent-link lessons for Anchor."""

import argparse
import os
import random
import re
import sys
from collections import Counter, defaultdict
from itertools import batched
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import anchor_sources
import assemble_distill500 as previous
import distill500 as distill
import evidence_tasks as tasks
import prepare_reader
import trace_reader
from distill500 import local, pack, sources
from relay_reader import MARK, read_frames


def fingerprint(ids):
    return distill.fingerprint((ids % MARK).tobytes())


QUESTION = re.compile(
    r"^(?:who(?:se|m)?|what|where|when|which|how (?:many|much|old|long|far|large|high|often))\b",
    re.IGNORECASE,
)
FUNCTION = {
    "what",
    "when",
    "where",
    "which",
    "whom",
    "who",
    "was",
    "were",
    "will",
    "does",
    "this",
    "that",
    "with",
    "from",
    "about",
    "into",
    "have",
    "more",
    "than",
    "many",
    "there",
    "they",
    "their",
    "these",
    "before",
    "after",
    "being",
    "according",
}


def relevant(q, a, lines, vocabulary):
    if not QUESTION.match(q) or "  " in q or len(q) >= 180:
        return False
    words = sources.words(q)
    if any(len(w) >= 4 and w not in vocabulary and not w.isdigit() for w in words):
        return False
    if q.lower().startswith("when ") and not re.search(
        r"\d|\b(?:century|war|january|february|march|april|may|june|july|august|september|october|november|december)\b",
        a,
        re.IGNORECASE,
    ):
        return False
    if a.strip().casefold() in {
        "this",
        "that",
        "he",
        "she",
        "it",
        "they",
        "him",
        "her",
        "yes",
        "no",
    }:
        return False
    hit = tasks.match(lines, q, [a])
    if not hit:
        return False
    terms = {w for w in words if len(w) >= 4 and w not in FUNCTION}
    overlap = terms.intersection(sources.words(lines[hit[0]]))
    return len(overlap) >= 2 and len(overlap) * 3 >= len(terms)


def questions(row, title, held):
    """Use only unambiguous spans at the supplied offset, never guessed answers."""
    context, q = row["context"], row["question"].strip()
    answers = row["answers"]
    if len(answers["text"]) != 1 or len(answers["answer_start"]) != 1:
        return
    a, i = answers["text"][0], answers["answer_start"][0]
    if not (
        16 <= len(q) <= 180
        and q.endswith("?")
        and q.count("?") == 1
        and len(sources.words(q)) >= 4
        and "\n" not in q
        and a
        and a == a.strip()
        and 1 <= len(a) <= 75
        and i >= 0
        and context[i : i + len(a)] == a
        and tasks.literal([context], a) == 0
        and context.casefold().count(a.casefold()) == 1
        and a.casefold() not in q.casefold()
        and a.casefold() not in title.casefold()
        and not distill.JUNK.search(q)
        and not held.matches(q)
    ):
        return
    return q, a


def matched(lines, q, a, missing, rng):
    """Three sentences for both examples. Preserve either text or question."""
    hit = tasks.match(lines, q, [a])
    if not hit:
        return
    index, _ = hit
    options = [s for i, s in enumerate(lines) if i != index]
    if len(options) < (2 if missing else 3):
        return
    words = set(sources.words(q))
    rng.shuffle(options)
    options.sort(key=lambda s: -len(words.intersection(sources.words(s))))
    pos = options[:2]
    j = rng.randrange(3)
    pos.insert(j, lines[index])
    neg = pos.copy()
    if not missing:
        neg[j] = options[2]
    return tasks.Pair(
        "human" if missing else "removed", tuple(pos), q, j, (a,), tuple(neg), missing or q
    )


def examples(folder, held):
    import pyarrow.parquet as pq

    titles, absent = {}, defaultdict(list)
    asked = set()
    for prompt, labels in prepare_reader.questions(folder.parent / "train-v2.0.json"):
        head, question = prompt.rsplit("\nQuestion: ", 1)
        title, _, context = head.partition("] ")
        if context not in titles:
            titles[context] = None if held.matches(context) else title[1:]
        q = question.removesuffix("\nAnswer:")
        asked.add(" ".join(sources.words(q)))
        if not labels and not held.matches(q):
            absent[context].append(q)
    vocabulary = {w for text in titles for w in sources.words(text)}
    rng = random.Random(9207)
    for key in ("adv", "syn"):
        data = pq.ParquetFile(anchor_sources.source(folder / "source", key))
        for batch in data.iter_batches(batch_size=1024):
            for row in batch.to_pylist():
                context = row["context"]
                title = titles.get(context)
                if not title or not (hit := questions(row, title, held)):
                    continue
                q, a = hit
                norm = " ".join(sources.words(q))
                if norm in asked:
                    continue
                lines = tuple(tasks.sentences(context))
                if not relevant(q, a, lines, vocabulary):
                    continue
                asked.add(norm)
                yield key, ((f"[{title}] {context}\nQuestion: {q}\nAnswer:", a),)
                if len(lines) < 3 or len(set(lines)) != len(lines):
                    continue
                miss = absent[context][-1] if absent[context] and rng.randrange(2) else None
                pair = matched(lines, q, a, miss, rng)
                if not pair:
                    continue
                if miss:
                    absent[context].pop()
                style = rng.randrange(10)
                if style < 2:
                    yield "select", pair.tasks("evidence")
                elif style < 4:
                    yield (
                        "faq",
                        tuple(
                            (
                                p.replace("\nQuestion: ", "\nQ: ").removesuffix("\nAnswer:")
                                + "\nA:",
                                label,
                            )
                            for p, label in pair.tasks("extract")
                        ),
                    )
                else:
                    yield pair.kind, pair.tasks("extract")


def linked(cache, original, held):
    rng = random.Random(6042)
    pool = trace_reader.chains(cache, original, held)
    for item in rng.sample(pool, len(pool)):
        for missing in (True, False):
            pair = item.view(rng, break_link=missing)
            yield "link" if missing else "end", pair.tasks("extract")


def encode(stream, tok, old):
    """Keep pairs atomic, unmarked prompts, and a bounded fraction of weighted labels."""
    seen = set()
    rng = random.Random(3104)
    for batch in batched(stream, 512):
        labels = [item for _, group in batch for item in group]
        x = iter(tok.encode([p for p, _ in labels], add_bos=True, num_threads=4))
        y = iter(tok.encode([a for _, a in labels], add_eos=True, num_threads=4))
        for name, group in batch:
            rows = []
            keys = set()
            for _ in group:
                prompt, answer = next(x), next(y)
                if (
                    len(prompt) + len(answer) > 1024
                    or not 2 <= len(answer) <= 16
                    or tok.unk_id() in answer
                    or tok.unk_id() in prompt
                ):
                    continue
                mark = rng.randrange(4 if len(group) == 1 else 3) == 0
                ids = np.asarray(prompt + answer, dtype="<u2")
                if fingerprint(ids) in old:
                    continue
                keys.add(fingerprint(ids[: len(prompt)]))
                if mark:
                    ids[len(prompt) :] += MARK
                rows.append(ids)
            if len(group) == len(rows) == len(keys) and not keys.intersection(seen):
                seen.update(keys)
                yield name, rows


def generate(folder, original):
    from contextlib import ExitStack
    from itertools import chain

    cache = folder.parent
    distill.setup(cache, cache / "arc-easy-4160597d.parquet")
    pinned, _ = previous.prior(cache)
    old = {fingerprint(row) for data in pinned for row in read_frames(data)}
    print("retained exercises checked", len(old), flush=True)
    qs = examples(folder, distill.heldout)
    joins = linked(cache, original, distill.heldout)
    counts = defaultdict(Counter)
    directory = folder / "spans"
    directory.mkdir(mode=0o700)
    with ExitStack() as stack:
        outputs = {}
        for name, rows in encode(chain(qs, joins), distill.tokenizer, old):
            if name not in outputs:
                outputs[name] = stack.enter_context((directory / (name + ".u16")).open("xb"))
            out = outputs[name]
            counts[name]["groups"] += 1
            for row in rows:
                out.write(len(row).to_bytes(2, "little"))
                out.write(row.tobytes())
                counts[name]["targets"] += len(row)
                counts[name]["marked"] += int(np.count_nonzero(row >= MARK))
    for name, count in counts.items():
        print(name, dict(count), flush=True)
        count["sha256"] = local.file_hash(directory / (name + ".u16"))
    pack.atomic(directory / "inputs.json", pack.canonical(dict(counts)))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("original", type=Path)
    args = parser.parse_args()
    generate(args.folder, args.original)
