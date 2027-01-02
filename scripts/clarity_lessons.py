# SPDX-License-Identifier: Apache-2.0
"""Select intact explanations and worked arithmetic without rewriting."""

import re
from operator import add, mul, sub, truediv

_WORD = re.compile("[a-z]+")
_COMMON = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "for",
    "from",
    "has",
    "have",
    "if",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "they",
    "this",
    "to",
    "we",
    "when",
    "which",
    "will",
    "with",
    "you",
}
_LINKS = {"if", "when", "since", "while", "then", "so", "but", "whereas", "although"}
_BAD = re.compile(
    r"https?://|www\.|\ufffd|[\x00-\x08\x0e-\x1f]|_{3}|\.{3}|\u2026|"
    r"\?\?|={2}|[+*/=]\s*[*/=+]|[a-z]{32}|\d{13}|\b([a-z]{2,})(?:\s+\1){2}\b|"
    r"\b(?:(?:chapter|section|figure|table|exercise|page) \d|"
    r"(?:previous|next|earlier|following|above|below|provided|given) "
    r"(?:chapter|section|lesson|unit|passage|extract|article|image|diagram|figure|"
    r"graph|table|questions?|options?)|"
    r"(?:mentioned|described|discussed|shown|given|illustrated|explained|seen|"
    r"diagram|figure|graph|table|image|passage|text|extract) (?:above|below|earlier|provided)|"
    r"according to the (?:text|passage|extract)|as an ai|language model)\b"
)
_FRAME = re.compile(
    r"(?m)^\s*(?:[-*+]\s|[\u2022#]|\(?\d+[.)]\s|[a-z]\)\s)|"
    r"\b(?:in (?:this|our) (?:chapter|section|course|lesson|unit|module)|"
    r"let(?:'s| us) (?:explore|dive|delve|embark)|we (?:will|shall) "
    r"(?:explore|learn|discuss|examine|cover)|delve into|welcome to|in conclusion|"
    r"to sum up|in summary|learning objectives?|by the end of|test your knowledge|"
    r"try it yourself|answer the following|fill in the blank|review questions?|"
    r"multiple choice|true or false|further reading|bibliography)\b|"
    r"^(?:introduction|conclusion|summary|activities|exercises?|practice|"
    r"questions?|answers?|activity|step|problem|solution|chapter|unit)\b[: \d\n]"
)
_DEPENDENT = re.compile(
    r"""^["'(*# \u201c]*(?:it|its|he|she|his|her|they|their|these|those|this|that|"""
    r"such|another|also|instead|then|thus|therefore|moreover|furthermore|however|"
    r"consequently|similarly|likewise|secondly|finally|for (?:example|instance)|"
    r"as a result|in (?:addition|contrast)|on the other hand|now that|but|and)\b"
)
_BREAK = re.compile(r"\r?\n(?:[ \t]*\r?\n)+")
_END = re.compile(r"""[.!?]["'\u201d\u2019)*]*$""")
_EXAMPLE = re.compile(
    r"\b(?:for example|for instance|such as|imagine|suppose|consider|"
    r"like a|one example|to illustrate)\b"
)
_CAUSE = re.compile(
    r"\b(?:because|therefore|so that|as a result|consequently|which means|"
    r"this means|due to|causes?|leads? to|results? in|allows?|prevents?|thus)\b"
)
_CONCEPT = re.compile(
    r"\b(?:refers to|defined as|known as|called|means|occurs when|consists of|"
    r"describes|measures|depends on|in other words|unlike|rather than)\b"
)


def _broken(s: str) -> bool:
    return bool(_BAD.search(s)) or any(
        s.count(left) != s.count(right) for left, right in ("()", "[]", "{}")
    )


def _prose(s: str) -> tuple[int, int, bool, bool] | None:
    if not _END.search(s) or _FRAME.search(s) or _broken(s):
        return None
    words = _WORD.findall(s)
    unique = set(words)
    n = len(words)
    letters = sum(map(len, words))
    sentences = len(re.findall(r"[.!?](?!\w)", s))
    if (
        n < 7
        or len(unique & _COMMON) < 2
        or len(unique) < n * 0.34
        or letters < len(s) * 0.64
        or s.count("\\") > 3
        or not 5 * sentences <= n <= sentences * 48
    ):
        return None
    quality = (
        3 * bool(_CONCEPT.search(s))
        + min(3, len(unique & _LINKS))
        + 2 * (10 <= n / sentences <= 26)
        - 3 * (letters > n * 5.9)
    )
    return sentences, quality, bool(_EXAMPLE.search(s)), bool(_CAUSE.search(s))


def textbook(text: str) -> list[tuple[int, str]]:
    """Rank contiguous windows. A rejected paragraph breaks every open window."""
    text = text.strip()
    if len(text) < 550:
        return []
    spans = []
    start = 0
    for gap in _BREAK.finditer(text):
        spans.append((start, gap.start()))
        start = gap.end()
    spans.append((start, len(text)))

    ranked = []
    window = []
    for start, end in spans:
        s = text[start:end].strip().lower()
        features = _prose(s) if 35 <= len(s) <= 2150 else None
        if not features:
            window.clear()
            continue
        window.append((start, s, features))
        sentences = quality = 0
        example = cause = False
        seen = set()
        for count, (left, paragraph, data) in enumerate(reversed(window), 1):
            size = end - left
            if size > 2150 or paragraph in seen:
                break
            seen.add(paragraph)
            ns, q, ex, why = data
            sentences += ns
            quality += q
            example |= ex
            cause |= why
            if size < 550 or sentences < 3 or _DEPENDENT.match(paragraph):
                continue
            score = (
                10
                + 3 * quality // count
                + 5 * example
                + 6 * cause
                + 5 * (example and cause)
                + min(sentences, 8)
                - abs(size - 1350) // 200
            )
            ranked.append((score, left, end))
    ranked.sort(key=lambda item: -item[0])
    return [(score, text[left:end].strip()) for score, left, end in ranked[:4]]


_UNSOLVED = re.compile(
    r"\b(?:cannot|can't|could not|impossible|insufficient|not enough|no solution|"
    r"not possible|no (?:valid|unique|real|integer|correct) (?:answer|solution)|"
    r"more information|missing information|contradiction|inconsistent|ambiguous|"
    r"mistake|error|typo|apologize|sorry|recalculate|check the question|"
    r"not (?:given|provided|specified)|does not make sense)\b"
)
_ASK = re.compile(r"\?|\b(?:find|calculate|determine|solve|evaluate|compute|how many)\b")
_MATH = re.compile(
    r"[+*/=\u00d7\u00f7\u2212]|\d\s*-\s*\d|\\(?:times|div|frac)|"
    r"\b(?:add|subtract|multiply|divide|sum|difference|product|twice|half|"
    r"adding|subtracting|multiplying|dividing|plus|minus|times)\b"
)
_ADVANCED = re.compile(
    r"\\(?:int|sum|lim|begin|end|matrix|infty|partial)|"
    r"\b(?:integral|derivative|logarithm|quadratic|polynomial|matrix|sin|cos|tan)\b"
)
_RESULT = re.compile(r"\b(?:so|therefore|thus|hence|altogether|in total|answer|result)\b")
_FINAL = re.compile(r"(?:get|answer is|result is|total is) (-?\d+)(?: [a-z]+)?[.!]?$")
_NUMBER = r"(-?\d{1,9}(?:\.\d{1,6})?)"
_CALC = re.compile(
    rf"(?:^|:\s*|[.!?]\s+){_NUMBER}\s*([+*/x\u00d7\u00f7\u2212-])\s*{_NUMBER}"
    rf"\s*=\s*{_NUMBER}(?:[.!]?| [a-z]+[.!]?)$"
)
_OPS = {
    "+": add,
    "-": sub,
    "\u2212": sub,
    "*": mul,
    "x": mul,
    "\u00d7": mul,
    "/": truediv,
    "\u00f7": truediv,
}


def _arithmetic(lines: list[str]) -> int:
    """Check isolated binary equations, never fragments of larger expressions."""
    checked = 0
    for index, line in enumerate(lines):
        if "=" not in line or not (match := _CALC.search(line)):
            continue
        left, op, right, value = match.groups()
        if op in ("/", "\u00f7") and float(right) == 0:
            return -1
        expected = _OPS[op](float(left), float(right))
        tolerance = 0.005 if op in ("/", "\u00f7") else 0
        if abs(expected - float(value)) > tolerance + 1e-7:
            return -1
        if (
            index == len(lines) - 2
            and (final := _FINAL.search(lines[-1]))
            and float(value) != float(final[1])
            and not (
                "rounded to the nearest whole number" in lines[-1]
                and abs(float(value) - int(final[1])) < 0.5
            )
        ):
            return -1
        checked += 1
    return checked


def worked(question: str, answer: str) -> list[tuple[int, str]]:
    """Keep explained, concluded numerical solutions with original formatting."""
    question, answer = question.strip(), answer.strip()
    size = len(question) + len(answer) + 2
    if not (20 <= len(question) <= 750 and len(answer) >= 100 and size <= 2250):
        return []
    q, a = question.lower(), answer.lower()
    if (
        not _ASK.search(q)
        or not re.search(r"\d", q)
        or not _MATH.search(a)
        or _broken(q)
        or _broken(a)
        or _UNSOLVED.search(a)
        or _ADVANCED.search(q + " " + a)
        or a.count("\\") > 65
    ):
        return []
    lines = [line.strip() for line in a.splitlines() if line.strip()]
    last = lines[-1]
    if (
        not re.search(r"\d", last[-150:])
        or last.endswith(("?", ":", ",", "=", "+", "-", "/", "\\"))
        or len(lines) - len(set(lines)) > max(1, len(lines) // 5)
    ):
        return []
    words = _WORD.findall(a)
    unique = set(words)
    if len(words) < 17 or len(unique & _COMMON) < 4 or len(unique) < len(words) * 0.3:
        return []
    checked = _arithmetic(lines)
    if checked < 0:
        return []
    score = (
        15
        + 3 * min(checked, 3)
        + 2 * min(3, a.count("="))
        + 2 * min(4, len(unique & _LINKS))
        + 4 * bool(_RESULT.search(last[-150:]))
        + 3 * bool(_CAUSE.search(a))
        + 3 * question.endswith("?")
        + 2 * question[0].isupper()
        - abs(size - 1050) // 220
        - a.count("\\") // 6
    )
    return [(score, question + "\n\n" + answer)]
