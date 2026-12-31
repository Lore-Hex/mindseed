# SPDX-License-Identifier: Apache-2.0
"""Local dev questions and held-out manual comprehension. No downloads or judge API."""
import argparse
import json
import math
import random
import re
import string
import sys
from collections import Counter
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_reader

# Fictional product guides, written separately from the training generator.
MANUALS = (
    ("Rill R7 tide recorder", "sampling interval", "15 seconds", "60 seconds",
     "Rill R7S", "probe", "quartz", "ceramic", "radio frequency"),
    ("Kestrel plotter", "paper width", "310 mm", "420 mm",
     "Kestrel Plus", "cartridge", "indigo", "cyan", "paper weight"),
    ("Pelham observatory", "public opening", "08:40", "10:15",
     "Pelham annex", "entrance", "archway", "courtyard", "closing time"),
    ("Nacre audio logger", "sample rate", "16 kHz", "48 kHz",
     "Nacre Mini", "connector", "round", "square", "battery life"),
)


@dataclass(frozen=True)
class Case:
    kind: str
    prompt: str
    options: tuple[str, ...]
    expected: int


def cases():
    rng = random.Random(9083)
    for name, field, old, new, sibling, part, first, second, missing in MANUALS:
        base = f"{name} guide. Later editions replace earlier ones."
        question = f"What is the {field} for {name}?"
        a, b, c, d = rng.sample("ABCD", 4)
        initial = f"[{a}] Edition 2. {name}: {field} is {old}."
        revision = f"[{b}] Edition 3. {name}: {field} is {new}."
        distractor = f"[{c}] Edition 4. {sibling}: {field} is {new}."
        unknown = "Not stated."
        conflict = f"Conflicting records [{a}] [{b}]."
        options = (f"{old} [{a}].", f"{new} [{b}].", unknown, conflict)

        def item(kind, rows, query, choices, correct, base=base):
            rng.shuffle(rows)
            variants = rng.sample(choices, len(choices))
            prompt = "\n".join([base, *rows, f"Question: {query}", "Answer:"])
            return Case(kind, prompt, tuple(variants), variants.index(choices[correct]))

        yield item("original", [initial, distractor], question, options, 0)
        yield item("revised", [initial, revision, distractor], question, options, 1)
        yield item("conflict", [initial, revision.replace("Edition 3", "Edition 2"),
                               distractor], question, options, 3)
        yield item("absent", [initial, revision, distractor],
                   f"What is the {missing} for {name}?", options, 2)
        yield item("citation", [initial, revision, distractor], question,
                   (f"{new} [{a}].", f"{new} [{b}].", f"{new} [{c}].", f"{old} [{a}]."), 1)
        selected = rng.choice(("J", "K"))
        rows = [f"[{a}] {name} uses kit {selected}.", f"[{b}] Kit J has the {first} {part}.",
                f"[{c}] Kit K has the {second} {part}.", f"[{d}] {sibling} uses kit K."]
        yield item("combine", rows, f"Which {part} does {name} use?",
                   (f"{first} [{a}] [{b}].", f"{second} [{a}] [{c}].", unknown,
                    f"{second} [{d}] [{c}]."), int(selected == "K"))


def score(predict):
    hits, totals = Counter(), Counter()
    pairs = 0
    for case in cases():
        # The predictor never gets the labels, case type or answer key.
        picked = predict(case.prompt, case.options)
        if picked not in range(len(case.options)):
            raise ValueError("invalid response")
        right = picked == case.expected
        totals[case.kind] += 1
        hits[case.kind] += right
        if case.kind == "original":
            original = right
        elif case.kind == "revised":
            pairs += original and right
    return {"correct": hits.total(), "questions": totals.total(),
            "correct_by_type": dict(hits), "counts": dict(totals),
            "both_editions_correct": pairs}


def evaluate(model, tok):
    """Mean conditional log-probability of each complete answer including its citations."""
    import torch

    device = next(model.parameters()).device

    @torch.inference_mode()
    def choose(prompt, options):
        prefix = tok.encode(prompt, add_bos=True)
        endings = [tok.encode(answer) for answer in options]
        width = max(map(len, endings))
        rows = [prefix + ids + [0] * (width - len(ids)) for ids in endings]
        ids = torch.tensor(rows, device=device)
        logits = model(ids[:, :-1])[:, len(prefix)-1:].float()
        logp = logits.log_softmax(-1).gather(-1, ids[:, len(prefix):, None]).squeeze(-1)
        scores = [row[:len(end)].mean().item() for row, end in zip(logp, endings, strict=True)]
        if not all(map(math.isfinite, scores)):
            raise ValueError("non-finite score")
        return scores.index(max(scores))

    training = model.training
    model.eval()
    try:
        return score(choose)
    finally:
        model.train(training)


def normalized(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def squad_tokens(text):
    """SQuAD 2.0 English normalization: lowercase, strip punctuation, drop articles."""
    clean = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", clean).split()


def squad_scores(prediction, answers):
    """Best exact match and token F1 over nonempty references, or the empty answer."""
    predicted = squad_tokens(prediction)
    golds = [words for answer in answers if (words := squad_tokens(answer))]
    if not golds or not predicted:
        same = float(not golds and not predicted)
        return same, same
    counts = Counter(predicted)
    f1 = max(2 * (counts & Counter(gold)).total() / (len(gold) + len(predicted))
             for gold in golds)
    return float(predicted in golds), f1


def greedy_answer(model, tok, prompt):
    """Keep the question and answer prefix when a passage exceeds the model context."""
    import torch

    device = next(model.parameters()).device
    ids = tok.encode(prompt, add_bos=True)
    if len(ids) > 1024 - 16:
        ids = ids[:1] + ids[-1007:]
    output = []
    with torch.inference_mode():
        for _ in range(16):
            batch = torch.tensor([ids + output], device=device)
            token = model(batch)[0, -1].argmax().item()
            if token == tok.eos_id():
                break
            output.append(token)
    return tok.decode(output)


def answerable_rows(tok, dev):
    """Preserve the 224 original sample positions, then emit distinct new prompts."""
    rows = list(prepare_reader.questions(dev, dev=True))
    random.Random(1997).shuffle(rows)
    seen = set()
    eligible = 0
    for prompt, answers in rows:
        if not answers or len(tok.encode(prompt, add_bos=True)) + 16 > 1024:
            continue
        eligible += 1
        if eligible > 224 and prompt in seen:
            continue
        seen.add(prompt)
        yield prompt, answers


def span_check(model, tok, dev):
    """Score only answerable questions beyond all three prior samples. No refusal credit."""
    exact = refused = 0
    f1 = 0.0
    for total, (prompt, answers) in enumerate(islice(answerable_rows(tok, dev), 224, None), 1):
        raw = greedy_answer(model, tok, prompt)
        if not raw.strip() or normalized(raw) == "not stated":
            refused += 1
        else:
            hit, partial = squad_scores(raw, answers)
            exact += int(hit)
            f1 += partial
        if total == 128:
            return {"n": total, "exact_answers": exact, "refused_or_blank": refused,
                    "exact": 100 * exact / total, "f1": 100 * f1 / total}
    raise ValueError("incomplete answer-only sample")


def passage_pairs(tok, dev):
    """Deterministic pairs with disjoint reference sets, one pair per passage."""
    rows = answerable_rows(tok, dev)
    # Exclude whole passages from the three mixed samples' positives and Span check.
    exclude = {prompt.rsplit("\nQuestion:", 1)[0] for prompt, _ in islice(rows, 224 + 128)}
    pending = {}
    for prompt, answers in rows:
        passage, separator, _ = prompt.rpartition("\nQuestion:")
        if not separator or passage in exclude:
            continue
        references = {tuple(squad_tokens(a)) for a in answers} - {(), ("not", "stated")}
        if not references:
            continue
        if passage not in pending:
            pending[passage] = prompt, references
            continue
        first, gold = pending[passage]
        if first == prompt or not references.isdisjoint(gold):
            continue
        exclude.add(passage)
        yield first, gold, prompt, references


def paired_sample(tok, dev, *, holdout=False):
    """Ask independently. The second sample excludes the first 64 and earlier negatives."""
    examples = passage_pairs(tok, dev)
    if holdout:
        # Preserve the first 64 exactly before applying the stricter exclusion.
        examples = islice(examples, 64, None)
        rows = list(prepare_reader.questions(dev, dev=True))
        random.Random(1997).shuffle(rows)
        absent = (p.rsplit("\nQuestion:", 1)[0] for p, answers in rows
                  if not answers and len(tok.encode(p, add_bos=True)) + 16 <= 1024)
        seen = set(islice(absent, 224))
        examples = (pair for pair in examples if pair[0].rsplit("\nQuestion:", 1)[0] not in seen)
    count = 400 if holdout else 64
    chosen = list(islice(examples, count))
    if len(chosen) != count:
        raise ValueError("incomplete paired sample")
    return chosen


def paired_check(model, tok, dev, *, holdout=False, batch_answer=None):
    chosen = paired_sample(tok, dev, holdout=holdout)
    count = len(chosen)
    exact = 0
    order = []
    prompts = [p for first, _, second, _ in chosen for p in (first, second)]
    predictions = (batch_answer(model, tok, prompts) if batch_answer else
                   [greedy_answer(model, tok, p) for p in prompts])
    if len(predictions) != len(prompts):
        raise ValueError("incomplete reading answers")
    for i, (_, gold, _, references) in enumerate(chosen):
        a = tuple(squad_tokens(predictions[2*i])) in gold
        b = tuple(squad_tokens(predictions[2*i + 1])) in references
        exact += a + b
        order.append("1" if a and b else "0")
    result = {"pairs": count, "exact_answers": exact, "both_correct": order.count("1")}
    if holdout:
        result["order"] = "".join(order)
    return result


def reading_test(model, tok, dev, per_class=32, *, skip_per_class=0):
    """Use per_class=None for the full dev split. Never drop long examples there."""
    if skip_per_class < 0 or (per_class is None and skip_per_class):
        raise ValueError("cannot offset the full dev split")
    rng = random.Random(1997)
    rows = list(prepare_reader.questions(dev, dev=True))
    rng.shuffle(rows)
    counts = Counter()
    skipped = Counter()
    excluded = set()
    hits = Counter(answerable=0, absent=0, false_refusals=0)
    metrics = Counter()
    for prompt, answers in rows:
        kind = "answerable" if answers else "absent"
        if per_class is not None and counts[kind] >= per_class:
            continue
        if len(tok.encode(prompt, add_bos=True)) + 16 > 1024:
            if per_class is not None:
                continue
            metrics["left_truncated"] += 1
        if skipped[kind] < skip_per_class:
            skipped[kind] += 1
            excluded.add(prompt)
            continue
        if prompt in excluded:
            continue
        counts[kind] += 1
        raw = greedy_answer(model, tok, prompt)
        prediction = normalized(raw)
        abstained = prediction == "not stated"
        exact, f1 = squad_scores("" if abstained else raw, answers)
        metrics["exact"] += exact
        metrics["f1"] += f1
        metrics[kind+"_exact"] += exact
        metrics[kind+"_f1"] += f1
        metrics["blank"] += not raw.strip()
        if answers:
            hits[kind] += bool(prediction) and prediction in {normalized(a) for a in answers}
            hits["false_refusals"] += abstained
        else:
            hits[kind] += abstained
        if per_class is not None and counts.total() == 2 * per_class:
            break
    n = counts.total()
    if not n or n != (len(rows) if per_class is None else per_class * 2):
        raise ValueError("incomplete held-out evaluation")
    scores = {key: 100 * metrics[key] / denominator
              for prefix, denominator in (("", n), ("answerable_", counts["answerable"]),
                                          ("absent_", counts["absent"]))
              for key in (prefix+"exact", prefix+"f1")}
    return {"n_per_class": per_class, **hits, "squad_v2": {
        "split": "dev" if per_class is None else "balanced_dev_sample",
        "counts": dict(counts), "blank": metrics["blank"], "skipped_per_class": skip_per_class,
        "left_truncated": metrics["left_truncated"], **scores}}


if __name__ == "__main__":
    import score_classroom
    import sentencepiece as spm

    from mindseed import local, mix

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("dev", type=Path)
    p.add_argument("ids", nargs="+")
    split = p.add_mutually_exclusive_group()
    split.add_argument("--full-squad", action="store_true", help="score all SQuAD 2.0 dev questions")
    split.add_argument("--additional", action="store_true",
                       help="next 128 eligible questions per class, excluding the original 64")
    split.add_argument("--grounded-check", action="store_true",
                       help="next 64 per class after both prior samples (skip 32 + 128 per class)")
    split.add_argument("--span-check", action="store_true",
                       help="next 128 answerable prompts after the first 224, no refusal credit")
    split.add_argument("--paired-check", action="store_true",
                       help="64 further passages with two different answerable questions each")
    split.add_argument("--paired-holdout", action="store_true",
                       help="400 new passages beyond the 64-pair check, with per-pair scores")
    args = p.parse_args()
    vocab = mix.verify(args.base, mix.load(args.base, mix.MS50_ROOT))
    tok = spm.SentencePieceProcessor(model_proto=vocab)
    cache = local.cache_dir()
    for key in args.ids:
        build = local.checked_build(cache, local.resolve_id(cache, key))
        if not build or build[1].get("profile") != "ms-50m" or build[1].get("quant") != "Q8_0":
            raise ValueError("expected a verified MS-50M Q8 build")
        model = score_classroom.load_q8(build[0])
        if args.paired_check or args.paired_holdout:
            dev = paired_check(model, tok, args.dev, holdout=args.paired_holdout)
        elif args.span_check:
            dev = span_check(model, tok, args.dev)
        elif args.grounded_check:
            dev = reading_test(model, tok, args.dev, 64, skip_per_class=160)
        elif args.additional:
            dev = reading_test(model, tok, args.dev, 128, skip_per_class=32)
        else:
            dev = reading_test(model, tok, args.dev, None if args.full_squad else 32)
        print(json.dumps({"root": build[1]["root"], "manuals": evaluate(model, tok),
                          "dev": dev}), flush=True)
