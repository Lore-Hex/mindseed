# SPDX-License-Identifier: Apache-2.0
"""Offline matched reading and transfer checks. No answer selection or retraining."""

import argparse
import json
import os
import random
import re
import sys
from collections import Counter
from decimal import Decimal
from itertools import islice
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import bench_8gpu as gpu
import prepare_reader
import reader_exam
import score_classroom as sc
from compare_wsp50 import batch_answer
from train_wsp50 import tokenizer

from mindseed import local, pack

LAYOUTS = [
    ("The customer paid \u0024{p}.", "The balance due is \u0024{b}.", " "),
    ("The amount paid was \u0024{p}.", "The remaining balance was \u0024{b}.", " "),
    ("PAID:\t\u0024{p}.00", "BALANCE DUE:\t\u0024{b}.00", "\n"),
    ("amt paid ... USD {p}.00", "bal. due ... USD {b}.00", "   |   "),
]
NEW_LAYOUTS = [
    ("Payment on file: {p} dollars", "Yet to be collected: {b} dollars", "\n - "),
    ("{p} USD already settled", "{b} USD remains payable", "; "),
    ("Funds credited = {p}", "Funds to collect = {b}", "  //  "),
    ("The shop has received {p} dollars.", "Another {b} dollars must be sent.", " "),
]


def numeric(out):
    values = re.findall(r"[+-]?\d+(?:\.\d+)?", out.replace(",", ""))
    return Decimal(values[0]) if len(values) == 1 else None


def receipts(model, tok, *, fresh=False):
    rng = random.Random(321404 if fresh else 6109)
    amounts = [rng.sample(range(101, 999), 2) for _ in range(64)]
    quiz = ["How much did the customer pay?", "How much is still owed?"]
    if fresh:
        quiz = ["What sum has been paid so far?", "What sum is left to pay?"]
    scores = []
    for paid, due, sep in NEW_LAYOUTS if fresh else LAYOUTS:
        batch = []
        for i, (a, b) in enumerate(amounts):
            fields = [paid, due] if i % 2 == 0 else [due, paid]
            for x, y in [(a, b), (b, a)]:
                text = sep.join(fields).format(p=x, b=y)
                for question, expected in zip(quiz, (x, y), strict=True):
                    batch.append(
                        ("[Receipt] " + text + "\nQuestion: " + question + "\nAnswer:", expected)
                    )
        pred = batch_answer(model, tok, [x[0] for x in batch])
        vals = [numeric(v) for v in pred]
        ok = [v == r[1] for v, r in zip(vals, batch, strict=True)]
        scores.append(
            {
                "hits": sum(ok),
                "both": sum(all(ok[i : i + 2]) for i in range(0, len(ok), 2)),
                "all4": sum(all(ok[i : i + 4]) for i in range(0, len(ok), 4)),
                "same_number": sum(
                    vals[i] is not None and vals[i] == vals[i + 1] for i in range(0, len(ok), 2)
                ),
                "order": "".join("1" if b else "0" for b in ok),
            }
        )
    return {
        **{k: sum(r[k] for r in scores) for k in ("hits", "both", "all4", "same_number")},
        "by_layout": scores,
    }


def label_check(model, tok, familiar):
    prompts = []
    gold = []
    for i in range(64):
        a, b = 1307 + i * 7, 8267 - i * 11
        for x, y in [(a, b), (b, a)]:
            labels = (
                ["payment received: $" + str(x), "unpaid amount: $" + str(y)]
                if familiar
                else ["paid: $" + str(x), "balance due: $" + str(y)]
            )
            if i % 2:
                labels.reverse()
            doc = "[Record M" + str(104000 + i) + "] " + " | ".join(labels)
            for q in [
                ("What is the payment received?", "What is the unpaid amount?"),
                ("How much did the customer pay?", "How much is still owed?"),
            ]:
                for question, ans in zip(q, (x, y), strict=True):
                    prompts.append(doc + "\nQuestion: " + question + "\nAnswer:")
                    gold.append(ans)
    vals = [numeric(t) for t in batch_answer(model, tok, prompts)]
    hits = [v == g for v, g in zip(vals, gold, strict=True)]
    return {
        kind: sum(all(hits[i : i + 2]) for i in range(j, len(hits), 4))
        for j, kind in [(0, "template"), (2, "customer")]
    }


def overlap(answers, pairs):
    refs = [r for _, a, _, b in pairs for r in (a, b)]
    contains = 0
    f1 = 0.0
    for pred, gold in zip(answers, refs, strict=True):
        y = tuple(reader_exam.squad_tokens(pred))
        contains += int(any(a == y[i : i + len(a)] for a in gold for i in range(len(y))))
        f1 += max(2 * sum((Counter(a) & Counter(y)).values()) / (len(y) + len(a)) for a in gold)
    return {"contains": contains, "token_f1_pct": round(100 * f1 / len(answers), 2)}


def number_edits(tok, dev):
    """Probe sensitivity to a single changed span outside the paired reading sets."""
    seen = {
        p.rsplit("\nQuestion:", 1)[0] for p, _ in islice(reader_exam.answerable_rows(tok, dev), 352)
    }
    for held in (False, True):
        pairs = reader_exam.paired_sample(tok, dev, holdout=held)
        seen.update(pair[0].rsplit("\nQuestion:", 1)[0] for pair in pairs)
    rng = random.Random(71)
    for prompt, refs in reader_exam.answerable_rows(tok, dev):
        passage, sep, question = prompt.rpartition("\nQuestion:")
        gold = {s.strip() for s in refs}
        if passage in seen or not sep or len(gold) != 1:
            continue
        ans = next(iter(gold))
        if not re.fullmatch(r"[1-9]\d{1,3}", ans) or ans in question:
            continue
        matches = list(re.finditer(r"\b" + ans + r"\b", passage))
        if len(matches) != 1:
            continue
        i, j = matches[0].span()
        if re.search(r"\d[.,]$", passage[:i]) or re.match(r"[.,]\d", passage[j:]):
            continue
        digits = [digit for digit in "0123456789" if ans[:-1] + digit not in prompt]
        if not digits:
            continue
        changed = ans[:-1] + rng.choice(digits)
        edited = passage[:i] + changed + passage[j:] + sep + question
        if len(tok.encode(edited, add_bos=True)) + 16 > 1024:
            continue
        seen.add(passage)
        yield prompt, ans, edited, changed


def number_check(model, tok, dev):
    edits = list(number_edits(tok, dev))
    prompts = [p for old, _, new, _ in edits for p in (old, new)]
    answers = batch_answer(model, tok, prompts)
    if not edits or len(answers) != len(prompts):
        raise ValueError("incomplete number challenge")
    correct = [
        reader_exam.squad_tokens(out) == [target]
        for out, target in zip(answers, [t for _, a, _, b in edits for t in (a, b)], strict=True)
    ]
    order = "".join(
        "1" if a and b else "0" for a, b in zip(correct[::2], correct[1::2], strict=True)
    )
    return {
        "pairs": len(order),
        "original": sum(correct[::2]),
        "modified": sum(correct[1::2]),
        "both": order.count("1"),
        "order": order,
        "sample_sha256": pack.digest(pack.canonical(edits)),
    }


def score(args):
    torch.set_num_threads(1)
    info = json.loads(args.receipt.read_bytes())
    ident = info["build_id"]
    model_path, plan = local.checked_build(
        local.cache_dir(), local.resolve_id(local.cache_dir(), ident)
    )
    recipe = plan["recipe"].removeprefix("public-ablation-v1:")
    if (
        recipe not in (*gpu.SINGLE_RUNS, gpu.RESTARTS)
        or plan["root"] != gpu.public_root(recipe)
        or plan["profile"] != "ms-100m"
        or local.file_hash(model_path) != info["sha256"]
        or plan["tokens"] != info["targets"]
        or plan["quant"] != "Q8_0"
    ):
        raise ValueError("wrong comparison")
    tok = tokenizer(args.cache / "ms-50m-1b/tokenizer.model")
    model = sc.load_q8(model_path, dims=gpu.trial_shape(recipe)).to("mps").eval()
    dev = args.cache / "dev-v2.0.json"
    report = {"sha256": info["sha256"], "recipe": recipe, "targets": plan["tokens"]}
    answers = []

    def collect(net, sp, questions):
        answers.extend(batch_answer(net, sp, questions))
        return answers

    reading = reader_exam.paired_check(model, tok, dev, holdout=True, batch_answer=collect)
    if len(answers) != 800 or len(reading["order"]) != 400:
        raise ValueError("reading size")
    reading["false_abstentions"] = sum(
        reader_exam.squad_tokens(s) == reader_exam.squad_tokens("not stated") for s in answers
    )
    reading.update(overlap(answers, reader_exam.paired_sample(tok, dev, holdout=True)))
    report["labels"] = {
        "familiar": label_check(model, tok, True),
        "changed": label_check(model, tok, False),
    }
    report["reading"] = reading
    report["number_edits"] = number_check(model, tok, dev)
    print(
        recipe,
        "reading",
        reading["exact_answers"],
        reading["both_correct"],
        reading["false_abstentions"],
        flush=True,
    )
    bits = sc.arc(
        model_path, (args.cache / "llama-b13733").resolve(), args.arc, test=True, metal=True
    )
    if len(bits) != 2365:
        raise ValueError("ARC size")
    report["arc"] = {"correct": int(sum(bits)), "order": "".join(map(str, bits))}
    print(recipe, "arc", sum(bits), flush=True)
    for name in ("receipt", "transfer"):
        r = receipts(model, tok, fresh=name == "transfer")
        report[name] = r
        print(recipe, name, {k: v for k, v in r.items() if k != "by_layout"}, flush=True)
    rows = list(prepare_reader.questions(dev, dev=True))
    random.Random(1997).shuffle(rows)
    absent = [p for p, refs in rows if not refs and len(tok.encode(p, add_bos=True)) + 16 <= 1024][
        :224
    ]
    report["unanswerable"] = {
        "n": len(absent),
        "correct": sum(
            reader_exam.squad_tokens(x) == reader_exam.squad_tokens("not stated")
            for x in batch_answer(model, tok, absent)
        ),
    }
    print(recipe, report["unanswerable"], flush=True)
    with args.output.open("xb") as f:
        f.write(pack.canonical(report))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("receipt", "cache", "arc", "output"):
        parser.add_argument(k, type=Path)
    score(parser.parse_args())
