# SPDX-License-Identifier: Apache-2.0
"""Exact two-title lookup on a reproducible subset of real HotpotQA validation questions."""

import hashlib
from collections import Counter

from bridge_lookup import follow, span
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


def identity(ids):
    results = {
        "split_sha256": PIN,
        "ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
    }
    if results["ids_sha256"] != IDS:
        raise ValueError("changed evaluation sample")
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


def lookup(path, tok, generate, normal):
    """Two actual calls against the complete distractor validation title index."""
    import pyarrow.parquet as pq

    selected = cases(path, tok)
    results = identity(row[0] for row in selected)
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
