# SPDX-License-Identifier: Apache-2.0
"""Grounded training only: different questions per passage and cross-document joins."""

import itertools
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import anchor_prose
import anchor_qa
import anchor_sources
import assemble_focus as prior
import evidence_tasks as tasks
from distill500 import JUNK, local, reading

# Names are readers of the supplied excerpts, never asserted to be the authors.
READERS = (
    "Ada",
    "Ann",
    "Lily",
    "Eva",
    "Jade",
    "Leo",
    "Omar",
    "Ken",
    "Joe",
    "Joy",
    "Alice",
    "Paul",
    "Victor",
    "Tina",
    "Alma",
    "Hugo",
    "Max",
    "Ava",
    "Roy",
    "David",
    "Maya",
    "Ivy",
    "Mark",
    "Nora",
    "Rob",
    "Sara",
    "Luis",
    "Tom",
    "Ben",
    "Sam",
    "Lucy",
    "Emma",
    "Dan",
    "Rachel",
    "Harry",
    "Will",
    "Kim",
    "Zoe",
    "Luke",
    "Pete",
)
TERM = re.compile(r"\b[A-Za-z]{5,18}\b")
WEAK = frozenset(
    [
        "these",
        "there",
        "those",
        "other",
        "their",
        "which",
        "where",
        "before",
        "after",
        "although",
        "until",
        "unlike",
        "between",
        "called",
        "during",
        "about",
        "while",
        "might",
        "could",
        "known",
        "would",
        "became",
        "though",
        "being",
        "among",
        "since",
        "however",
        "people",
        "within",
        "first",
        "across",
        "under",
        "several",
        "while",
        "according",
        "following",
        "through",
        "another",
        "general",
        "popular",
        "often",
        "against",
        "second",
        "around",
        "later",
        "using",
        "based",
        "large",
        "still",
        "years",
        "different",
        "number",
        "include",
        "including",
        "found",
        "began",
        "rather",
        "small",
        "important",
        "because",
        "around",
        "named",
        "almost",
        "without",
    ]
)


def multi_qa(cache, held):
    """Keep complete paragraphs with two or more disjoint literal support sentences."""
    import pyarrow.parquet as pq

    if local.file_hash(anchor_sources.MANIFEST) != prior.ANCHOR["sources"]:
        raise ValueError("source list changed")
    grouped = defaultdict(dict)
    for name in ("adv", "syn"):
        src = anchor_sources.source(cache / "anchor1b/source", name)
        for batch in pq.ParquetFile(src).iter_batches(batch_size=1024):
            for row in batch.to_pylist():
                passage = row["context"]
                if not 180 <= len(passage) <= 1850 or JUNK.search(passage):
                    continue
                pair = anchor_qa.questions(row, row["title"], held)
                if not pair:
                    continue
                question, answer = pair
                if anchor_qa.QUESTION.match(question) and len(answer.split()) <= 8:
                    grouped[passage].setdefault(question.casefold(), (question, answer))
    rng = random.Random(46109)
    for passage, questions in grouped.items():
        if len(questions) < 2 or held.matches(passage):
            continue
        sentences = list(tasks.sentences(passage))
        chosen = {}
        candidates = list(questions.values())
        rng.shuffle(candidates)
        for q, a in candidates:
            hit = tasks.match(sentences, q, [a])
            if hit and len(sentences[hit[0]]) <= 350:
                chosen.setdefault(hit[0], (q, a))
        if len(chosen) < 2:
            continue
        turns = []
        for i, (q, a) in itertools.islice(chosen.items(), 4):
            turns.append(f"Question: {q}\nAnswer: {a}\nEvidence: {sentences[i]}")
        yield "multi_qa", passage + "\n" + "\n".join(turns)


def paragraphs(cache, tok):
    """Unused pre-screened Wiki paragraphs, all input shards and prior exclusions pinned."""
    ledger = cache / "anchor1b/build/passages.tsv"
    used = set(reading.checked(ledger, prior.ANCHOR["passages_sha256"]).read_text().splitlines())
    seen = set()
    for group in prior.ANCHOR["wiki"].values():
        for shard, pin in group["pool"].items():
            folder = cache / "anchor1b"
            src = reading.checked(folder / (shard + ".u16"), pin["sha256"])
            idx = reading.checked(folder / (shard + ".idx"), pin["index"])
            ids = np.memmap(src, mode="r", dtype="<u2")
            rows = np.fromfile(idx, anchor_prose.INDEX)
            for i in np.argsort(-rows["score"], kind="stable"):
                score, start, n, row, line, prefix = rows[i].tolist()
                key = f"{shard}\t{row}\t{line}"
                if key in used or prefix in seen or not 80 <= n <= 310 or score < 20:
                    continue
                seen.add(prefix)
                header, sep, text = tok.decode(ids[start : start + n].tolist()).partition("] ")
                if sep and header.startswith("[") and 3 <= len(header) <= 56:
                    yield header[1:], text


def clue(text, other, rng):
    # A unique content word fixes the evidence. Find a second word from
    # the same sentence for a distinct question about the other excerpt.
    disallow = {x.casefold() for x in TERM.findall(other)} | WEAK
    tokens = TERM.findall(text)
    counts = Counter(x.casefold() for x in tokens)
    choices = []
    for sentence in tasks.sentences(text):
        words = [
            w
            for w in TERM.findall(sentence)
            if w.casefold() not in disallow and counts[w.casefold()] == 1
        ]
        if len(words) >= 2 and 44 <= len(sentence) <= 240:
            choices.append((sentence, words))
    if choices:
        sentence, words = rng.choice(choices)
        key, hidden = rng.sample(words, 2)
        return key, re.sub(r"\b" + hidden + r"\b", "____", sentence, count=1), hidden


def joined(left, right, rng):
    """A topic, its unique textual clue, and a shuffled assignment define two hops."""
    names = rng.sample(READERS, 2)
    docs = (left, right)
    if left[0].casefold() == right[0].casefold():
        return
    hints = [clue(body, docs[1 - i][1], rng) for i, (_, body) in enumerate(docs)]
    if not all(hints):
        return
    i = rng.randrange(2)
    j = 1 - i
    (title, _), (other, _) = docs[i], docs[j]
    key, _, _ = hints[i]
    _, gap, answer = hints[j]
    role, action = rng.choice(
        [
            ("reviewer", "review"),
            ("reader", "read"),
            ("editor", "edit"),
            ("translator", "translate"),
            ("presenter", "present"),
            ("researcher", "study"),
        ]
    )
    assignments = [f'{p} will {action} "{t}".' for p, (t, _) in zip(names, docs, strict=True)]
    rng.shuffle(assignments)
    notes = [f"[{t}] {body}" for t, body in docs]
    rng.shuffle(notes)
    setup = " ".join(assignments)
    notes.insert(rng.choice((0, 2)), setup)
    query = rng.choice(
        [
            f'Who will {action} the passage that mentions "{key}"?',
            f'Which {role} has the entry with the word "{key}"?',
            f'The word "{key}" occurs in one excerpt. Who is its {role}?',
            f'I need the {role} for the text mentioning "{key}". Who is that?',
        ]
    )
    swap = rng.randrange(2)
    flip = rng.choice(
        [
            "If they exchange assignments, who would handle that same excerpt?",
            "Suppose they trade entries. Who would be responsible for it then?",
            "If the assignments were reversed, whose task would that become?",
        ]
        if swap
        else [
            "If only the order of the entries changed, who would have that task?",
            "If they kept their texts but exchanged seats, whose task would it be?",
            "If the deadline moved to Friday without a reassignment, who would handle it?",
        ]
    )
    fill = rng.choice(
        [
            "Which word is missing from this quotation",
            "What fills the blank in this line",
            "Can you recover the omitted word",
        ]
    )
    block = (
        f'Question: {query}\nAnswer: {names[i]}. The clue is in "{title}", '
        f"assigned to {names[i]}.\nQuestion: {flip}\nAnswer: {names[i ^ swap]}."
    )
    second = f'Question: {fill} from "{other}": {gap}\nAnswer: {answer}'
    turns = [block, second]
    rng.shuffle(turns)
    return "\n".join(notes + turns)


def cross_document(cache, tok):
    rng = random.Random(18421)
    pool = {}
    for title, text in paragraphs(cache, tok):
        # When possible use a related topic as the distractor.
        topics = sorted(set(text.lower().split()) & anchor_prose.SUBJECTS)
        key = rng.choice(topics) if topics else None
        if key not in pool:
            pool[key] = (title, text)
            continue
        lesson = joined(pool.pop(key), (title, text), rng)
        if lesson:
            yield "cross_document", lesson
