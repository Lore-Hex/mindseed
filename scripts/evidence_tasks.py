# SPDX-License-Identifier: Apache-2.0
"""Build answer-bearing and missing-evidence cases from real annotated paragraphs."""

import re
import string
from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby

BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
SHORT = re.compile(r"(?:\b[A-Z]|Mr|Mrs|Ms|Prof|Dr|St|Jr|Sr|e\.g|i\.e)\.$")


def sentences(text):
    """Conservative English segmentation. Keep source text unchanged within a span."""
    start = 0
    for m in BOUNDARY.finditer(text):
        if not SHORT.search(text[start : m.start()]):
            yield text[start : m.start()]
            start = m.end()
    yield text[start:]


def evidence_prompt(lines, question):
    if len(lines) != 3:
        raise ValueError("expected three sentences")
    context = "\n".join(f"[{i}] {s}" for i, s in enumerate(lines, 1))
    return f"{context}\nQuestion: {question}\nEvidence:"


def answer_prompt(lines, question):
    return "\n".join(lines) + f"\nQuestion: {question}\nAnswer:"


def position(output, shift):
    label = output.strip()
    return (int(label) - 1 + shift) % 3 if label in {"1", "2", "3"} else None


def stable_choice(outputs):
    """Map three cyclic rotations back to the same original source."""
    if len(outputs) != 3:
        raise ValueError("expected three choices")
    picks = {position(s, i) for i, s in enumerate(outputs)}
    return picks.pop() if len(picks) == 1 else None


def literal(lines, answer):
    """Find an unambiguous whole-word span, never a refusal or article."""
    cleaned = answer.lower().translate(str.maketrans("", "", string.punctuation))
    if not re.sub(r"\b(a|an|the)\b", " ", cleaned).strip():
        return None
    if " ".join(re.findall(r"\w+", answer.casefold())) == "not stated":
        return None
    pattern = re.compile(r"(?<!\w)" + re.escape(answer.strip()) + r"(?!\w)", re.IGNORECASE)
    hits = [i for i, s in enumerate(lines) if pattern.search(s)]
    return hits[0] if len(hits) == 1 else None


@dataclass(frozen=True)
class Pair:
    kind: str
    positive: tuple[str, ...]
    question: str
    index: int
    answers: tuple[str, ...]
    negative: tuple[str, ...]
    missing_question: str

    def tasks(self, mode):
        if mode == "evidence":
            return (
                (evidence_prompt(self.positive, self.question), str(self.index + 1)),
                (evidence_prompt(self.negative, self.missing_question), "0"),
            )
        if mode != "extract":
            raise ValueError("unknown task")
        return (
            (answer_prompt(self.positive, self.question), self.answers[0]),
            (answer_prompt(self.negative, self.missing_question), "Not stated."),
        )


def match(lines, q, answers):
    """Require every reference to occur only in one shared sentence."""
    refs = tuple(dict.fromkeys(a.strip() for a in answers if a.strip()))
    if not refs or not q or any(a.casefold() in q.casefold() for a in refs):
        return
    hits = set()
    for a in refs:
        found = [i for i, line in enumerate(lines) if a.casefold() in line.casefold()]
        if len(found) != 1:
            return
        hits.update(found)
    if len(hits) == 1:
        return hits.pop(), refs


def groups(path, rng, *, dev=False, held=None):
    """Yield by paragraph, keeping validation sampling independent of the model."""
    # Local quote lookup needs the text helpers but not the training dependencies.
    from prepare_reader import questions

    def context(row):
        return row[0].rsplit("\nQuestion: ", 1)[0]

    for prefix, items in groupby(questions(path, dev=dev), key=context):
        passage = prefix.partition("] ")[2]
        if held and held.matches(passage):
            continue
        lines = list(sentences(passage))
        if len(lines) < 3 or len(set(lines)) != len(lines):
            continue
        labels = defaultdict(list)
        for text, answers in items:
            q = text.rsplit("\nQuestion: ", 1)[1].removesuffix("\nAnswer:").strip()
            if q and not (held and held.matches(q)):
                labels[q].extend(answers)
        absent = [q for q, a in labels.items() if not a]
        rng.shuffle(absent)
        result = []
        for question, answers in labels.items():
            hit = match(lines, question, answers)
            if not hit:
                continue
            correct, refs = hit
            choices = [s for i, s in enumerate(lines) if i != correct]
            rng.shuffle(choices)
            pos = choices[:2]
            idx = rng.randrange(3)
            pos.insert(idx, lines[correct])
            if len(choices) >= 3:
                neg = pos.copy()
                neg[idx] = choices[2]
                result.append(
                    Pair("removed", tuple(pos), question, idx, refs, tuple(neg), question)
                )
            if absent:
                result.append(
                    Pair("human", tuple(pos), question, idx, refs, tuple(pos), absent.pop())
                )
        if result:
            yield result
