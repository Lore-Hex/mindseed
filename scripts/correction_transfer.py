# SPDX-License-Identifier: Apache-2.0
"""Frozen MS-100M notes -> proposals -> a disposable LM edit versus lookup."""

import argparse
import json
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import corrections as c
import edit_retention as audit
import openwsp_facts as f
import score_corrections as grade

PATTERNS = {
    "capital": "Where is the seat of government in {}?",
    "currency": "What money do they spend in {}?",
    "colour": "What shade was selected for {}?",
    "founder": "Who started {}?",
    "language": "Which tongue do people speak in {}?",
    "material": "What is {} made from?",
    "year": "In what year was {} established?",
    "height": "How tall is {}?",
}


def proposals(records, replies):
    changes = []
    for row, response in zip(records, replies, strict=True):
        key = row.entity, row.relation
        table = {key: row.old}
        if c.apply_proposal(table, response):
            changes.append((f"{row.relation} of {row.entity}", table[key]))
    return changes


def scoped_lookup(changes, questions, before):
    # Require an explicit typed field rather than guessing what a name means.
    out = list(before)
    for i, question in enumerate(questions):
        keys = set(re.findall(r"[a-z]+", question.lower())) & c.FIELDS.keys()
        if len(keys) != 1:
            continue
        matches = [(k, v) for k, v in changes if k.partition(" of ")[0] in keys]
        out[i] = audit.retrieval(matches, [question], [before[i]])[0]
    return out


def grade_answers(rows, answers, before):
    n = len(rows)
    truth = [r.new.lower() for r in rows]
    bits = [x.rstrip(".!") == y for x, y in zip(answers[: 2 * n], truth * 2, strict=True)]
    controls = [
        bool(re.search(r"\b(?:" + pattern + r")\b", s))
        for (_, pattern), s in zip(audit.CONTROLS, answers[2 * n : -n], strict=True)
    ]
    return {
        "new_wrapper": sum(bits[:n]),
        "rewrite": sum(bits[n:]),
        "n": 2 * n,
        "exact": sum(bits),
        "both": sum(a and b for a, b in zip(bits[:n], bits[n:], strict=True)),
        "bits": bits,
        "controls": controls,
        "other_field_changed": sum(a != b for a, b in zip(answers[-n:], before[-n:], strict=True)),
    }


@torch.inference_mode()
def run(args):
    raw = json.loads(args.predictions.read_text())
    if raw["kind"] != "pretraining" or raw["targets"] not in (10**9, 2 * 10**9):
        raise ValueError("pretraining predictions required")
    rows = list(grade.tasks(args.split, 32))
    # Each ambiguous note is a separate counterfactual, not another update to the same key.
    pos = [r for r in rows if not r.abstain]
    answers = raw[args.split]["model"]["predictions"]
    changes = proposals(pos, [a for a, r in zip(answers, rows, strict=True) if not r.abstain])
    questions = (
        [f"For the {r.relation} of {r.entity}, supply the entry to put on file." for r in pos]
        + [PATTERNS[r.relation].format(r.entity) for r in pos]
        + [q for q, _ in audit.CONTROLS]
        + [
            f"What is the {'language' if r.relation != 'language' else 'currency'} of {r.entity}?"
            for r in pos
        ]
    )
    report = {
        "split": args.split,
        "sha256": raw["sha256"],
        "subject": args.model.name,
        "writes": len(changes),
        "subjects": len(pos),
        "targets": raw["targets"],
    }
    model, tok = f.load_subject(args)
    prompts = [f.chat(tok, q) for q in questions]
    before = f.generate(model, tok, prompts)
    report["base"] = grade_answers(pos, before, before)
    # No fallback to a gold value. Unresolved queries get the original answer.
    lookup = audit.retrieval(changes, questions, before)
    report["lookup"] = grade_answers(pos, lookup, before)
    report["scoped"] = grade_answers(pos, scoped_lookup(changes, questions, before), before)
    if changes:
        paras = f.wiki_rows(args.wiki)
        weight = model.get_output_embeddings().weight
        ids = torch.tensor(
            sorted({i for _, v in changes for i in tok.encode(v, add_special_tokens=False)})
        )
        original = weight.index_select(0, ids.to(weight.device)).clone()
        base = audit.losses(model, tok, paras, ids)
        try:
            f.edit(model, tok, changes, "replay")
            report["tied"] = grade_answers(pos, f.generate(model, tok, prompts), before)
            after = audit.losses(model, tok, paras, ids)
        finally:
            weight.index_copy_(0, ids.to(weight.device), original)
            if not torch.equal(weight.index_select(0, ids.to(weight.device)), original):
                raise ValueError("restoration failure")
        report["loss"] = {
            k: {"before": base[k]["nll"], "after": after[k]["nll"], "n": base[k]["n"]}
            for k in ("all", "input", "target")
        }
    for name in ("base", "lookup", "scoped", "tied"):
        if name in report:
            result = report[name]
            result["broken"] = sum(
                b and not a
                for b, a in zip(report["base"]["controls"], result["controls"], strict=True)
            )
            print(name, result["exact"], result["rewrite"], result["broken"], flush=True)
    with args.report.open("x") as out:
        json.dump(report, out, allow_nan=False, indent=2)
        out.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "predictions", "wiki", "report"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--transfer", action="store_true")
    parser.add_argument("--split", choices=("notes", "canonical"), default="notes")
    parser.add_argument("--device", default="mps", choices=("mps", "cpu", "cuda"))
    run(parser.parse_args())
