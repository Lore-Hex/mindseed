# SPDX-License-Identifier: Apache-2.0
"""Offline, English paragraph screening. Higher scores rank better; zero rejects.

prose_assess returns (score, tags). Tags identify the first failed screen,
or the kinds of explanatory evidence found in an accepted passage. This is
a style and completeness filter, not a factual accuracy check.
"""

import re

__all__ = ["prose_assess", "prose_score"]

_WORD = re.compile(r"[a-z]+(?:['-][a-z]+)*")
_SPACE = re.compile(r"\s+")
_END = re.compile(r"""[.?!]["')\]}\u2019\u201d]*$""")
_BREAK = re.compile(r"""[.?!]["')\]}\u2019\u201d]*\s+""")
_WEB = re.compile(
    r"https?://|www\.|@[\w.-]+\.\w+|<[/!]?[a-z][^>]{0,80}>|"
    r"&(?:nbsp|lt|gt|amp|#\d+);|\{\{|\}\}|\[edit\]|\[[^\]]{0,80}\]\("
)
_JUNK = re.compile(
    r"\b(?:all rights reserved|copyright|privacy policy|cookie policy|accept cookies|"
    r"terms of (?:use|service)|click here|skip to (?:main )?content|learn more about our|"
    r"read more|subscribe (?:to|now)|sign (?:in|up) (?:to|for)|follow us|"
    r"share this (?:post|article)|related (?:posts|articles)|leave a (?:reply|comment)|"
    r"download (?:the |this )?pdf|advertisement|last (?:modified|updated) on|"
    r"retrieved (?:on|from)|citation needed|answer key|multiple choice|"
    r"buy now|contact us|free trial|in (?:this|the next) (?:post|article|lesson|chapter)"
    r"|learning objectives|by the end of this|did you know|fun facts?|"
    r"as an ai language model|lorem ipsum)\b|[\u00a9\ufffd]"
)
_CONTEXT = re.compile(
    r"^(?:[a-z]\)|\(\d+\)|\d+[.)]\s|\.{2,}|\u2026|"
    r"(?:it|its|they|their|these|those|this|such|he|she|his|her|"
    r"however|therefore|thus|hence|instead|moreover|consequently|"
    r"in contrast|on the other hand|as a result|for example|for instance|"
    r"also|then|finally|secondly|in addition|as noted)\b)|"
    r"\b(?:above|below) (?:example|equation|diagram|table|figure)|"
    r"\b(?:shown|described|mentioned|discussed|noted|explained|given|seen) "
    r"(?:earlier|above|below|previously)|\b(?:as follows|the following):?$|"
    r"\b(?:previous|next|following|preceding) (?:section|chapter|paragraph|diagram|"
    r"table|figure|page|video)|\b(?:fig(?:ure)?\.?|table|appendix|section|equation|eq\.)"
    r"\s*\(?\d+\b|\b(?:diagram|image|table|figure|graph|equation) (?:above|below)\b"
)
_ASSERT = re.compile(
    r"\b(?:everyone knows|it is (?:obvious|self-evident|well known) that|"
    r"without (?:a )?doubt|needless to say|goes without saying|"
    r"experts (?:agree|say)|studies (?:show|prove) that|guaranteed to|"
    r"you won't believe|one of the (?:best|greatest)|in my opinion)\b"
)
_LIST = re.compile(r"(?m)^\s*(?:[-*#|\u2022]|\(?\d+[.)])\s+")
_YEAR = re.compile(r"\b(?:1[5-9]|20)\d\d\b")
_MATH = re.compile(r"[=<>+\u00d7\u00f7\u2212\u2248\u2264\u2265]|\d\s*[-*/^]\s*\d")
_CAP = re.compile(r"\b[A-Z][a-z]+\b")
_STOP = frozenset(
    [
        "a",
        "an",
        "the",
        "this",
        "that",
        "these",
        "those",
        "it",
        "its",
        "itself",
        "they",
        "their",
        "them",
        "we",
        "our",
        "you",
        "your",
        "he",
        "she",
        "his",
        "her",
        "have",
        "has",
        "had",
        "did",
        "can",
        "could",
        "may",
        "might",
        "should",
        "would",
        "will",
        "do",
        "does",
        "done",
        "must",
        "is",
        "are",
        "am",
        "was",
        "were",
        "be",
        "being",
        "been",
        "to",
        "of",
        "as",
        "by",
        "or",
        "not",
        "at",
        "into",
        "for",
        "from",
        "with",
        "when",
        "but",
        "and",
        "on",
        "in",
        "no",
        "if",
        "so",
        "more",
        "which",
        "each",
        "some",
        "all",
        "any",
        "only",
        "than",
        "how",
        "there",
        "then",
        "where",
        "why",
        "also",
        "such",
        "other",
        "one",
        "two",
        "both",
        "same",
        "between",
        "under",
        "over",
        "before",
        "after",
        "because",
        "what",
        "most",
        "out",
        "about",
        "while",
        "first",
        "second",
        "next",
        "through",
        "used",
        "using",
        "use",
        "example",
        "different",
    ]
)


def _terms(pattern):
    return re.compile(r"\b(?:" + pattern + r")\b")


_SIGNALS = (
    (
        "cause",
        _terms(
            r"because|therefore|thus|hence|consequently|as a result|due to|so that|"
            r"for this reason|which (?:means|explains|makes)|this is why|"
            r"caus(?:e[sd]?|ing)|leads? to|results? (?:in|from)|depends? on|"
            r"accounts? for|arises? from|in turn|otherwise|thereby|since(?! \d)"
        ),
        15,
    ),
    (
        "definition",
        _terms(
            r"(?:is|are) (?:an? |the )?(?:type|form|measure|process|ratio|number|"
            r"amount|set|method|distance|difference|rate|ability|property|way|part|"
            r"system|force|quantity|term|study|product|sum|change|relationship) of|"
            r"(?:is|are) (?:also )?(?:called|known as|defined as|measured in)|"
            r"(?:is|are) (?:an? |the )?(?:process|way|method) (?:by|in|that|for)|"
            r"refers? to|consists? of|means? that|denotes?|represents?|"
            r"(?:is|are) (?:an? |the )?(?:device|material|substance|structure|"
            r"technique|method|tool|instrument|process|system|model) (?:that|used|for)|"
            r"we (?:call|define)|by definition|in other words|defined by|"
            r"the term \w+|stands? for"
        ),
        13,
    ),
    (
        "mechanism",
        _terms(
            r"(?:increas|decreas|reduc|produc|releas|chang|mov|creat|remov|"
            r"combin|provid|replac|determin|becom|generat|dissolv)(?:e[sd]?|ing)|"
            r"(?:allow|prevent|convert|absorb|transfer|expand|contract|form|"
            r"require|affect|contain|maintain|control|connect|limit|"
            r"pass|flow|occur|turn|shift|transform)(?:s|es|ed|ing)?|"
            r"(?:enabl|separat|requir)(?:e[sd]?|ing)|vary|varies|proportional|"
            r"inversely|directly related|in order to"
        ),
        8,
    ),
    (
        "condition",
        _terms(
            r"if|unless|when|whenever|provided that|as long as|even though|"
            r"whereas|unlike|rather than|in contrast|compared (?:to|with)|"
            r"on the other hand|in the absence of|increasing|decreasing"
        ),
        7,
    ),
    (
        "example",
        _terms(
            r"for example|for instance|such as|to illustrate|consider|suppose|"
            r"imagine|in practice|an example|to see (?:how|why)"
        ),
        7,
    ),
    (
        "procedure",
        _terms(
            r"first|next|finally|then|once|start by|begin by|before|after|"
            r"repeat|insert|check|ensure|adjust|select|press|attach|place|"
            r"connect|set the|turn the|make sure|measure|step \d+"
        ),
        5,
    ),
    (
        "derivation",
        _terms(
            r"(?:divid|substitut|calculat|rearrang|integrat|"
            r"differentiat|solv|comput|combin)(?:e[sd]?|ing)|"
            r"(?:multipl|simplif)(?:y|ying|ies|ied)|"
            r"subtract(?:ing|ed)?|add(?:ing|ed)?|yields?|equals?|equivalent to|"
            r"both sides|we (?:get|obtain|find)|it follows|implies|given that|"
            r"the equation|the formula|numerator|denominator|squared|square root"
        ),
        10,
    ),
)


def prose_assess(text: str) -> tuple[int, tuple[str, ...]]:
    """Return a rank in 1..100 and positive tags, or zero and a rejection tag."""
    text = text.strip()
    if not 250 <= len(text) <= 2500:
        return 0, ("length",)
    if (
        not _END.search(text)
        or text.endswith(("...", "\u2026."))
        or text.count("(") != text.count(")")
        or text.count("[") != text.count("]")
    ):
        return 0, ("fragment",)
    if text.count("|") >= 3 or len(_LIST.findall(text)) >= 2:
        return 0, ("list",)
    raw = _SPACE.sub(" ", text)
    s = raw.lower()
    if _WEB.search(s) or _JUNK.search(s):
        return 0, ("boilerplate",)
    if _CONTEXT.search(s):
        return 0, ("missing_context",)
    if _ASSERT.search(s):
        return 0, ("unsupported",)
    words = _WORD.findall(s)
    n = len(words)
    math = len(_MATH.findall(s))
    if n < 30 or sum(map(len, words)) < len(s) * (0.49 if math >= 2 else 0.63):
        return 0, ("noise",)
    distinct = set(words)
    if len(distinct & _STOP) < 6 or len(distinct) < n * 0.30 or raw.isupper():
        return 0, ("language_or_repetition",)
    sentences = _BREAK.split(s)
    ns = len(sentences)
    if ns < 2 or n > 52 * ns or s.count("?") > 1:
        return 0, ("fragment",)
    if (
        len(set(sentences)) < ns
        or any(len(line) > 650 for line in sentences)
        or re.search(r"\b(\w+)(?: \1\b){3}", s)
    ):
        return 0, ("repetition_or_runon",)
    if (
        s.count(",") + 2 * s.count(";") > max(7, n // 8)
        or len(_YEAR.findall(s)) >= max(3, n // 40)
        or len(_CAP.findall(raw)) - ns > n * 0.19
        or s.count("[") > max(2, n // 45)
    ):
        return 0, ("inventory",)

    counts = {}
    score = 0
    for tag, pattern, weight in _SIGNALS:
        hits = len(pattern.findall(s))
        counts[tag] = hits
        if hits:
            score += weight + 2 * min(hits - 1, 2)
    cause, define, mech, cond, example, steps, derive = counts.values()
    worked = derive and (math or derive >= 2 or steps or example)
    manual = steps >= 2 and (mech or cond or steps >= 3)
    if not (
        worked
        or manual
        or (cause + define and cause + define + mech + cond + example + derive >= 2)
        or (mech >= 2 and (cond or example or mech >= 4))
    ):
        return 0, ("weak_explanation",)

    # Prefer connected sentences over a sequence of unrelated statements.
    seen = set()
    linked = 0
    for sentence in sentences:
        terms = set(_WORD.findall(sentence)) - _STOP
        linked += bool(terms & seen)
        seen.update(terms)
    if ns >= 5 and not linked and not (worked or manual):
        return 0, ("disconnected",)
    score += round(14 * linked / (ns - 1))
    score += 8 if 11 <= n / ns <= 30 else 2
    score += 7 if worked else 0
    score += 6 if manual else 0
    score += 5 if cause and (mech or define) else 0
    score += min(9, round(120 * sum(counts.values()) / n))
    return min(score, 100), tuple(k for k, v in counts.items() if v)


def prose_score(text: str) -> int:
    """Rank one complete paragraph or a short, contiguous paragraph group."""
    return prose_assess(text)[0]
