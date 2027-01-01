# SPDX-License-Identifier: Apache-2.0
"""Matched support selection, deletion and refusal checks. Do not truncate prompts."""

import hashlib
import random
import re
from dataclasses import asdict
from itertools import permutations

import evidence_tasks as tasks
import reader_exam as exam
from evidence_lookup import all_terms

from mindseed import pack

N = 256
PIN = "82068524a12e6bc9e61d94dd13f3d08364384d009bae2a615c3ef2142d2a93ae"


def sample(path, tok):
    seen = {
        row[0].rsplit("\nQuestion:", 1)[0].partition("] ")[2]
        for row in exam.paired_sample(tok, path, holdout=True)
    }
    rng = random.Random(8295)
    pools = {"removed": [], "human": []}
    for group in tasks.groups(path, rng, dev=True):
        # Exclude whole paragraphs from the previous 800-question reading check.
        if any(group[0].positive[0] in p and all(s in p for s in group[0].positive) for p in seen):
            continue
        rng.shuffle(group)
        for pair in group:
            if not exam.squad_tokens(pair.answers[0]):
                continue
            if any(len(tok.encode(p, add_bos=True)) > 980 for p, _ in pair.tasks("evidence")):
                continue
            if any(len(tok.encode(ref, add_eos=True)) > 16 for ref in pair.answers):
                continue
            pools[pair.kind].append(pair)
            break
    if any(len(pool) < N for pool in pools.values()):
        raise ValueError("not enough distinct test paragraphs")
    for pool in pools.values():
        rng.shuffle(pool)
    return {name: rows[:N] for name, rows in pools.items()}


def digest(groups):
    rows = {name: [asdict(p) for p in pairs] for name, pairs in groups.items()}
    return hashlib.sha256(pack.canonical(rows)).hexdigest()


def specs():
    """Adapt held-out guide facts, not training sentences. Six orders are correlated."""
    for name, field, old, new, sibling, part, first, second, _ in exam.MANUALS:
        q = f"What is the {field} for {name}?"
        for x, y in ((old, new), (new, old)):
            lines = (
                f"The {field} for {name} is {x}.",
                f"The {field} for {sibling} is {y}.",
                f"The {part} for {name} is {first}.",
            )
            missing = (f"The {part} for {sibling} is {second}.", *lines[1:])
            for order in permutations(range(3)):
                yield tasks.Pair(
                    "guides",
                    tuple(lines[i] for i in order),
                    q,
                    order.index(0),
                    (x,),
                    tuple(missing[i] for i in order),
                    q,
                )


def lexical(lines, q):
    terms = set(re.findall(r"\w{3,}", q.casefold()))
    scores = [len(terms & set(re.findall(r"\w{3,}", s.casefold()))) for s in lines]
    return scores.index(max(scores)) if max(scores) and scores.count(max(scores)) == 1 else None


def terms_control(pairs):
    """Post-hoc, model-independent check for a unique literal match."""
    right = wrong = false = both = 0
    for pair in pairs:
        pos = all_terms(pair.positive, pair.question)
        neg = all_terms(pair.negative, pair.missing_question)
        right += pos == pair.index
        wrong += pos is not None and pos != pair.index
        false += neg is not None
        both += pos == pair.index and neg is None
    return {"supported": right, "wrong_sentence": wrong, "false_quotes": false, "both": both}


def score(pairs, generate):
    cases = [
        case
        for pair in pairs
        for case in ((pair.positive, pair.question), (pair.negative, pair.missing_question))
    ]
    answers = list(generate([tasks.answer_prompt(lines, q) for lines, q in cases]))
    selections = [
        list(generate([tasks.evidence_prompt(lines[i:] + lines[:i], q) for lines, q in cases]))
        for i in range(3)
    ]
    if any(len(row) != len(cases) for row in (answers, *selections)):
        raise ValueError("incomplete predictions")
    positive = answers[::2]
    absent = answers[1::2]
    exact = [
        int(exam.squad_scores(pred, pair.answers)[0])
        for pred, pair in zip(positive, pairs, strict=True)
    ]
    refusals = [exam.normalized(v) == "not stated" for v in absent]
    report = {
        "n": len(pairs),
        "terms_control": terms_control(pairs),
        "exact": sum(exact),
        "refusals": sum(refusals),
        "false_refusals": sum(exam.normalized(v) == "not stated" for v in positive),
        "answer_and_refuse": sum(x and y for x, y in zip(exact, refusals, strict=True)),
        "invalid_choices": sum(s.strip() not in {"0", "1", "2", "3"} for s in selections[0]),
        "explicit_zero_missing": sum(s.strip() == "0" for s in selections[0][1::2]),
    }
    methods = {"keywords": [], "answer_span": [], "choice": [], "stable": [], "confirmed": []}
    for j, ((lines, q), answer) in enumerate(zip(cases, answers, strict=True)):
        raw = [items[j] for items in selections]
        pick = tasks.stable_choice(raw)
        methods["keywords"].append(lexical(lines, q))
        methods["answer_span"].append(tasks.literal(lines, answer))
        methods["choice"].append(tasks.position(raw[0], 0))
        methods["stable"].append(pick)
        methods["confirmed"].append(pick if pick == tasks.literal(lines, answer) else None)
    for name, selected in methods.items():
        good = [pick == p.index for pick, p in zip(selected[::2], pairs, strict=True)]
        wrong = sum(
            pick is not None and not ok for pick, ok in zip(selected[::2], good, strict=True)
        )
        false = [pick is not None for pick in selected[1::2]]
        report[name] = {
            "supported": sum(good),
            "wrong_sentence": wrong,
            "false_quotes": sum(false),
            "both": sum(ok and not bad for ok, bad in zip(good, false, strict=True)),
            "support_order": "".join(str(int(v)) for v in good),
            "false_order": "".join(str(int(v)) for v in false),
        }
    return report


def evaluate(path, tok, generate):
    groups = sample(path, tok)
    if digest(groups) != PIN:
        raise ValueError("unexpected evidence evaluation split")
    report = {"sample_sha256": PIN}
    groups["guides"] = list(specs())
    for name, pairs in groups.items():
        result = score(pairs, generate)
        report[name] = result
        print(
            name,
            "exact",
            result["exact"],
            "refusals",
            result["refusals"],
            "supported/false quotes",
            [
                (k, result[k]["supported"], result[k]["false_quotes"])
                for k in ("keywords", "answer_span", "choice", "stable", "confirmed")
            ],
            flush=True,
        )
    return report
