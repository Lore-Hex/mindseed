# SPDX-License-Identifier: Apache-2.0
"""Select verbatim explanations from prose and opening exchanges."""

import re
from itertools import chain

if __package__:
    from . import clarity_lessons as clarity
else:
    import clarity_lessons as clarity


_MIN, _MAX = 1100, 2700
_DEPENDENT = re.compile(
    r"^(?:yet|so|or|because of this|in fact|in turn|in particular|additionally|"
    r"next|firstly|second|third|lastly|recall|as (?:we|you)|"
    r"the (?:above|latter|former|same|next|second|third|other)|"
    r"one (?:such|of these)|to (?:see|understand|illustrate) this)\b"
)
_REJECT = re.compile(
    r"[<>{}|\\^~=_\x60]|[\x7f-\x9f]|\*{2}|"
    r"(?m:^[ \t]*(?:(?:user|assistant|system|question|answer|solution|"
    r"example \d+|step \d+)\s*:|[a-e][.):] |[>*#-]))|"
    r"\b(?:as (?:noted|mentioned|explained|discussed|stated|shown) (?:earlier|before|above)|"
    r"(?:previous|preceding|following|earlier|next|above|below) "
    r"(?:discussion|example|paragraph|conversation|response|problem|message|part)|"
    r"your (?:question|request|prompt)|let['\u2019]s|i (?:hope|can help|will|am sorry)|"
    r"feel free|great question|happy to help|fascinating world|"
    r"correct (?:answer|option|choice)|answer is|which of (?:these|the following)|"
    r"all of the above|none of the above|choose the|true or false|"
    r"detonat\w*|explosives?|bombs?|firearms?|weapons?|poisons?|lethal|"
    r"suicide|self[- ]harm|overdose|dosages?|malware|phishing|ransomware|"
    r"keylogger|bypass|steal(?:ing)?|illicit|cocaine|methamphetamine|"
    r"weapon|dosage|hacking|break into|evade detection|harm yourself)\b"
)
_CHAT = re.compile(
    r"^(?:sure|certainly|of course|absolutely|yes|no|thanks?|thank you|hello|hey|"
    r"hi|here['\u2019]s|here (?:is|are)|okay|well|sorry|you['\u2019]re welcome)\b"
)
_REQUEST = re.compile(
    r"\b(?:write|draft|create|generate|pretend|rewrite|translate|summarize|"
    r"calculate|compute|solve|evaluate|how many|how much|what is the value|"
    r"riddle|quiz|test question|options|choices|code|script|step[- ]by[- ]step|"
    r"my|our|earlier|previous|again|above|below|this|these|those|the other one|"
    r"what about|how about|that answer|that happen|more detail)\b"
)
_GENERIC = clarity._COMMON | {
    "about", "between", "could", "does", "explain", "give", "happen", "happens",
    "might", "some", "there", "what", "where", "would", "your", "please", "more",
}
_LINK = re.compile(
    r"\b(?:because|therefore|consequently|thus|hence|as a result|so that|"
    r"which (?:means|makes|causes|leads|allows)|due to|caus(?:es?|ing)|"
    r"leads? to|results? (?:in|from)|depends? on|prevents?|allows?|enables?|"
    r"increases?|decreases?|reduces?|in turn|otherwise|thereby|forces?|"
    r"leading to|resulting in|making it|more likely|less likely|"
    r"stems? from|explains? why|in response to|so the|so it|so a|"
    r"if|when|whenever|unless|whereas|unlike|in contrast|rather than|instead of)\b"
)
_CONDITION = {"if", "when", "whenever", "unless"}
_CONTRAST = {"whereas", "unlike", "in contrast", "rather than", "instead of"}
_SENTENCE = re.compile(r"[.!?]\s+")


def _independent(s: str) -> bool:
    return not (clarity._DEPENDENT.match(s) or _DEPENDENT.match(s) or _CHAT.match(s))


def _features(s: str):
    """Count supporting sentences, not chains of synonyms in one sentence."""
    if not s[0].isupper() or not clarity._END.search(s):
        return None
    lower = s.lower()
    prose = clarity._prose(lower)
    if not prose or _REJECT.search(lower):
        return None
    sentences, quality, example, _ = prose
    cause = condition = contrast = 0
    seen = set()
    for sentence in _SENTENCE.split(lower):
        if len(sentence) > 480 or (len(sentence) > 20 and sentence in seen):
            return None
        seen.add(sentence)
        if not (kinds := set(_LINK.findall(sentence))):
            continue
        if kinds - _CONDITION - _CONTRAST:
            cause += 1
        elif kinds & _CONDITION:
            condition += 1
        else:
            contrast += 1
    concept = bool(clarity._CONCEPT.search(lower))
    return sentences, quality, cause, condition, contrast, example, concept


def _score(size, count, sentences, quality, cause, condition, contrast, example, concept):
    links = cause + condition + contrast
    if (
        sentences < 6
        or links < 2
        or links * 6 < sentences
        or not (cause or (condition and (contrast or concept)))
        or not (example or concept or contrast or (cause >= 2 and condition))
    ):
        return 0
    return (
        20
        + 2 * quality // count
        + 4 * min(cause, 4)
        + 3 * min(condition, 2)
        + 4 * bool(contrast)
        + 6 * example
        + 4 * concept
        + 20 * min(links, sentences) // sentences
        - abs(size - 2000) // 160
    )


def textbook(text: str) -> list[tuple[int, str]]:
    """Rank whole, adjacent paragraphs without normalizing their separators."""
    if not isinstance(text, str) or len(text) < _MIN:
        return []
    ranked = []
    window = []
    start = 0
    for gap in chain(clarity._BREAK.finditer(text), [None]):
        end = gap.start() if gap else len(text)
        raw = text[start:end]
        paragraph = raw.strip()
        left = start + len(raw) - len(raw.lstrip())
        start = gap.end() if gap else end
        features = _features(paragraph) if 35 <= len(paragraph) <= _MAX else None
        if not features:
            window.clear()
            continue
        right = left + len(paragraph)
        window.append((left, paragraph, _independent(paragraph.lower()), features))
        ns = quality = cause = condition = contrast = example = concept = 0
        seen = set()
        for count, (pos, part, independent, data) in enumerate(reversed(window), 1):
            size = right - pos
            if size > _MAX or part in seen:
                break
            seen.add(part)
            n, q, why, case, diff, ex, definition = data
            ns += n
            quality += q
            cause += why
            condition += case
            contrast += diff
            example |= ex
            concept |= definition
            if size < _MIN or not independent or paragraph.endswith("?"):
                continue
            score = _score(
                size, count, ns, quality, cause, condition, contrast, example, concept
            )
            if score:
                ranked.append((score, pos, right))
    result = []
    seen = set()
    for score, left, right in sorted(ranked, key=lambda item: -item[0]):
        passage = text[left:right]
        if passage not in seen:
            seen.add(passage)
            result.append((score, passage))
            if len(result) == 3:
                break
    return result


def dialogue(messages: list[dict]) -> list[tuple[int, str]]:
    """Only the opening pair has no prior conversation to depend on."""
    if not isinstance(messages, list) or len(messages) < 2:
        return []
    user, assistant = messages[:2]
    if not isinstance(user, dict) or not isinstance(assistant, dict):
        return []
    if user.get("role") != "user" or assistant.get("role") != "assistant":
        return []
    question, answer = user.get("content"), assistant.get("content")
    if not isinstance(question, str) or not isinstance(answer, str):
        return []
    question, answer = question.strip(), answer.strip()
    size = len(question) + 2 + len(answer)
    if not (_MIN <= size <= _MAX and 18 <= len(question) <= 420 and len(answer) >= 950):
        return []
    q, a = question.lower(), answer.lower()
    if (
        not question[0].isupper()
        or not q.endswith("?")
        or q.count("?") != 1
        or "\n" in q
        or not _independent(q)
        or _REQUEST.search(q)
        or _REJECT.search(q)
        or clarity._broken(q)
        or clarity._FRAME.search(q)
        or _CHAT.match(a)
        or a.endswith("?")
        or clarity._UNSOLVED.search(a)
    ):
        return []
    terms = {w for w in clarity._WORD.findall(q) if len(w) >= 4 and w not in _GENERIC}
    if not terms or terms.isdisjoint(clarity._WORD.findall(a)):
        return []
    data = _features(answer)
    if not data or not (score := _score(size, 1, *data)):
        return []
    return [(score, question + "\n\n" + answer)]
