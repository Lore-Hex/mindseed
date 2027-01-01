# SPDX-License-Identifier: Apache-2.0
"""Exact two-title lookup on a reproducible subset of real HotpotQA validation questions."""

import hashlib
import re
from collections import Counter

from bridge_lookup import follow, span
from bridge_tasks import hotpot, prompt

from mindseed import local

PIN = "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6"
COUNT = 512
IDS = "c7397baba4dd5b53afdb421784ad65fe1304c71000a25891473ec01f03741266"
PAIR_IDS = "961c3aea1c86a5b73af67d37bed13027b6b1f11378cbe7c8c88b1d825bd3f4e9"
EXTRA_COUNT = 256
EXTRA_IDS = "624ca0dd07e8baf5299093c03a34f168ac7ad2c894219b90cc89fadd2070f0aa"


def cases(path, tok, extra=False):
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
        if len(selected) == COUNT + (EXTRA_COUNT if extra else 0):
            if extra:
                identity(row[0] for row in selected[:COUNT])
                return selected[COUNT:]
            return selected
    raise ValueError("insufficient eligible validation rows")


def identity(ids, extra=False):
    results = {
        "split_sha256": PIN,
        "ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
    }
    if results["ids_sha256"] != (EXTRA_IDS if extra else IDS):
        raise ValueError("changed evaluation sample")
    return results


def competing_cases(selected, tok):
    """Greedily pair similar questions; never reuse an item or consult model outputs."""
    items = []
    for uid, start, link, _, anchor, target, _ in selected:
        question = start.removeprefix("Question: ").removesuffix("\nSearch:")
        body = link.rsplit("\nQuestion:", 1)[0]
        terms = set(re.findall(r"\w{4,}", question.casefold()))
        items.append((uid, question, body, anchor, target, terms))
    while items:
        a = items.pop(0)
        options = sorted(range(len(items)), key=lambda i: -len(a[5] & items[i][5]))
        for i in options:
            b = items[i]
            if any(span(t, y[1]) or span(t, y[2]) for x, y in ((a, b), (b, a)) for t in x[3:5]):
                continue
            group = [
                (prompt(x[1], left[2] + "\n" + right[2], "Search"), x[4])
                for left, right in ((a, b), (b, a))
                for x in (a, b)
            ]
            if any(len(tok.encode(p, add_bos=True)) > 1008 for p, _ in group):
                continue
            items.pop(i)
            yield (a[0], b[0]), group
            break


def compete(path, tok, generate, normal):
    """Both questions, both passage orders. Only the next search term is graded."""
    selected = cases(path, tok)
    results = identity(row[0] for row in selected)
    groups = list(competing_cases(selected, tok))
    if not groups:
        raise ValueError("no eligible pairs")
    ids = [key for keys, _ in groups for key in keys]
    results["pairs_sha256"] = hashlib.sha256("\n".join(ids).encode()).hexdigest()
    if results["pairs_sha256"] != PAIR_IDS or len(ids) != COUNT:
        raise ValueError("changed competing questions")
    prompts, labels = zip(*(row for _, group in groups for row in group), strict=True)
    bits = [
        p.strip().casefold() == s.casefold()
        for p, s in zip(generate(list(prompts)), labels, strict=True)
    ]
    for name, flags in (
        ("title", bits),
        ("all_four", [all(bits[i : i + 4]) for i in range(0, len(bits), 4)]),
    ):
        results[name] = {
            "n": len(flags),
            "correct": sum(flags),
            "order": "".join(str(int(v)) for v in flags),
        }
        print(name, sum(flags), "/", len(flags), flush=True)
    return results


def title_index(contexts):
    """Only resolve exact case-insensitive titles with one unambiguous body."""
    index = {}
    for doc in contexts:
        for name, sentences in zip(doc["title"], doc["sentences"], strict=True):
            key, body = name.casefold(), " ".join(sentences)
            if index.setdefault(key, body) != body:
                index[key] = None
    return {k: v for k, v in index.items() if v}


def link_errors(rows, first, both):
    """Classify only failures after a correct first lookup."""
    counts = {"invalid": 0, "repeated": 0, "other": 0}
    for row, start, done in zip(rows, first, both, strict=True):
        if start and not done:
            queries = [step["query"].casefold() for step in row["steps"]]
            if len(queries) < 2:
                counts["invalid"] += 1
            elif queries[0] == queries[1]:
                counts["repeated"] += 1
            else:
                counts["other"] += 1
    return counts


def lookup(path, tok, generate, normal, *, extra=False):
    """Two actual calls against the complete distractor validation title index."""
    import pyarrow.parquet as pq

    selected = cases(path, tok, extra)
    results = identity((row[0] for row in selected), extra)
    contexts = pq.read_table(path, columns=["context"]).column("context").to_pylist()
    index = title_index(contexts)
    del contexts
    results.update(documents=len(index))
    questions = [row[1].removeprefix("Question: ").removesuffix("\nSearch:") for row in selected]

    def retrieve(_, query):
        key = query.casefold()
        if key not in index:
            return []
        return [{"file": key, "text": index[key], "start": 0}]

    def bounded(prompts):
        # A wrong query may bring back a document longer than the model context.
        fit = [len(ids) <= 1008 for ids in tok.encode(prompts, add_bos=True)]
        keep = [p for p, ok in zip(prompts, fit, strict=True) if ok]
        outputs = iter(generate(keep) if keep else [])
        return [next(outputs) if ok else "" for ok in fit]

    rows = follow(questions, bounded, retrieve)
    first, both, cited, correct = [], [], [], []
    wrong_spans = Counter()
    for result, (*_, anchor, bridge, answer) in zip(rows, selected, strict=True):
        got = [hit["file"] for step in result["steps"] for hit in step["hits"]]
        first.append(got[:1] == [anchor.casefold()])
        both.append(got == [anchor.casefold(), bridge.casefold()])
        if first[-1] and not both[-1] and len(result["steps"]) == 2:
            query = result["steps"][1]["query"]
            if query.casefold() != anchor.casefold():
                if span(query, bridge):
                    wrong_spans["partial"] += 1
                elif span(bridge, query):
                    wrong_spans["extra_words"] += 1
                else:
                    wrong_spans["different_span"] += 1
        hit = result.get("citation")
        if hit:
            raw = index[hit["file"]].encode()[hit["start"] : hit["end"]]
            if raw.decode() != result["answer"]:
                raise ValueError("citation mismatch")
        cited.append(bool(hit))
        correct.append(both[-1] and cited[-1] and normal(result["answer"]) == normal(answer))
    results["link_errors"] = link_errors(rows, first, both)
    results["wrong_spans"] = dict(wrong_spans)
    for name, flags in (("first", first), ("both", both), ("cited", cited), ("grounded", correct)):
        results[name] = {
            "correct": sum(flags),
            "n": len(flags),
            "order": "".join(str(int(flag)) for flag in flags),
        }
        print(name, sum(flags), "/", len(flags), flush=True)
    return results


def evaluate(path, tok, generate, normal):
    ids, start, link, complete, first, second, answer = zip(*cases(path, tok), strict=True)
    results = identity(ids)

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
    # Keep the question fixed and ablate each passage in turn. The gold second
    # document is privileged information, not a retrieval result.
    prefix = [s.removesuffix("Search:") for s in link]
    first_only = [p + "Answer:" for p in prefix]
    second_only = []
    for first_prompt, full in zip(link, complete, strict=True):
        evidence, sep, _ = first_prompt.rpartition("\nQuestion: ")
        if not sep or not full.startswith(evidence + "\n"):
            raise ValueError("inconsistent two-passage prompt")
        second_only.append(full[len(evidence) + 1 :])
    without = list(generate(first_only))
    score(
        "answer_first_only", (normal(p) == normal(r) for p, r in zip(without, answer, strict=True))
    )
    score("abstain_first_only", (normal(p) == normal("Not stated.") for p in without))
    score(
        "answer_second_only",
        (normal(p) == normal(r) for p, r in zip(generate(second_only), answer, strict=True)),
    )
    return results
