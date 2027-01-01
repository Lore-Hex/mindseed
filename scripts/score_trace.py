# SPDX-License-Identifier: Apache-2.0
"""Can the model distinguish a supported answer from an unconnected fact?"""

import hashlib
import random

import score_evidence
import score_titles
from trace_tasks import chain

PIN = "0f417667dd484c0b181fda8e935de96f1ee70c0ef482656d549446802c6ca15b"


def sample(path, tok):
    import pyarrow.parquet as pq

    # cases verifies the split hash before opening the parquet.
    used = {r[0] for extra in (False, True) for r in score_titles.cases(path, tok, extra)}
    rows = pq.read_table(path).to_pylist()
    rows.sort(key=lambda r: hashlib.sha256(r["id"].encode()).digest())
    rng = random.Random(8433)
    seen = set()
    groups = {"link": [], "end": []}
    for row in rows:
        if row["id"] in used:
            continue
        item = chain(row)
        if item is None or item.question.casefold() in seen:
            continue
        case = item.view(rng, break_link=len(groups["link"]) == len(groups["end"]))
        if any(
            len(tok.encode(p, add_bos=True)) > 980
            for mode in ("evidence", "extract")
            for p, _ in case.tasks(mode)
        ):
            continue
        if len(tok.encode(item.answer, add_eos=True)) > 16:
            continue
        seen.add(item.question.casefold())
        groups[case.kind].append(case)
        if len(groups["end"]) == 128:
            break
    if score_evidence.digest(groups) != PIN:
        raise ValueError("unexpected trace evaluation split")
    return groups


def evaluate(path, tok, generate):
    report = {"sample_sha256": PIN}
    for name, pairs in sample(path, tok).items():
        scores = score_evidence.score(pairs, generate)
        print(
            name,
            "exact",
            scores["exact"],
            "answer and refuse",
            scores["answer_and_refuse"],
            "confirmed both",
            scores["confirmed"]["both"],
            flush=True,
        )
        report[name] = scores
    return report
