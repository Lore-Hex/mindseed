# SPDX-License-Identifier: Apache-2.0
"""Exact two-title lookup on a reproducible subset of real HotpotQA validation questions."""

import hashlib

from bridge_lookup import span
from bridge_tasks import hotpot

from mindseed import local

PIN = "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6"
COUNT = 512
IDS = "c7397baba4dd5b53afdb421784ad65fe1304c71000a25891473ec01f03741266"


def cases(path, tok):
    import pyarrow.parquet as pq

    if local.file_hash(path) != PIN:
        raise ValueError("expected HotpotQA distractor validation parquet")
    rows = pq.read_table(path).to_pylist()
    rows.sort(key=lambda r: hashlib.sha256(r["id"].encode()).digest())
    selected, used = [], set()
    for row in rows:
        pairs = list(hotpot(row))
        if len(pairs) != 3:
            continue
        (start, first), (link, second), (complete, answer) = pairs
        q = row["question"]
        body = link.rsplit("\nQuestion:", 1)[0]
        if (
            not span(first, q)
            or not span(second, body)
            or span(second, q)
            or answer.casefold() in link.casefold()
            or first in used
            or second in used
        ):
            continue
        if len(tok.encode(complete, add_bos=True)) > 1008:
            continue
        if any(len(tok.encode(target, add_eos=True)) > 16 for _, target in pairs):
            continue
        selected.append((row["id"], start, link, complete, first, second, answer))
        used.update((first, second))
        if len(selected) == COUNT:
            return selected
    raise ValueError("insufficient eligible validation rows")


def evaluate(path, tok, generate, normal):
    ids, start, link, complete, first, second, answer = zip(*cases(path, tok), strict=True)
    results = {
        "split_sha256": PIN,
        "ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
    }
    if results["ids_sha256"] != IDS:
        raise ValueError("changed evaluation sample")

    def score(name, flags):
        flags = list(flags)
        if len(flags) != COUNT:
            raise ValueError("missing model predictions")
        results[name] = {
            "correct": sum(flags),
            "n": COUNT,
            "order": "".join(str(int(v)) for v in flags),
        }
        print(name, sum(flags), "/", COUNT, flush=True)
        return flags

    # Teacher-forced stages localize errors. For a strict title index the logical
    # AND is also the end-to-end score: a wrong title can never be counted.
    def title(items, labels):
        for pred, ref in zip(generate(list(items)), labels, strict=True):
            yield pred.strip().casefold() == ref.casefold()

    a = score("anchor", title(start, first))
    b = score("bridge_given_anchor", title(link, second))
    c = score(
        "answer_given_both",
        (normal(p) == normal(r) for p, r in zip(generate(list(complete)), answer, strict=True)),
    )
    score("two_titles", (x and y for x, y in zip(a, b, strict=True)))
    score("all_three", (x and y and z for x, y, z in zip(a, b, c, strict=True)))
    return results
