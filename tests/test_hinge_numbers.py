# SPDX-License-Identifier: Apache-2.0
"""Isolated checks for the quantitative reading generator."""

import random
import re
import runpy
from collections import Counter, defaultdict
from pathlib import Path

import pytest

module = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "hinge_numbers.py"))
generate = module["generate"]


@pytest.mark.parametrize("flip", [False, True])
def test_examples(flip):
    rng = random.Random(781)
    seen = set()
    lengths = defaultdict(list)
    for i in range(5000):
        family, text, a, b = generate(rng, i, flip)
        assert text not in seen
        seen.add(text)
        assert (a != b) == flip
        assert text.count("?") == 2
        for part, answer in zip(text.split("\n\n"), (a, b), strict=True):
            facts, work = part.split("? ")
            assert len(facts.split()) >= 12
            assert work.startswith(answer + ". ")
            assert len(answer.split()) <= 4
            assert len(work.split()) > 20
            assert re.search(r"\d", work.removeprefix(answer + ". "))
        lengths[family].append(len(text.split()))
    assert len(lengths) >= 5
    for name, sizes in lengths.items():
        print(name, min(sizes), sum(sizes) // len(sizes), max(sizes))
        assert 145 <= min(sizes) and max(sizes) <= 310


def test_repeatable_without_index_signal():
    a, b = random.Random(101), random.Random(101)
    for i in range(200):
        assert generate(a, i, i % 4 != 0) == generate(b, 0, i % 4 != 0)


def test_scores_regression():
    rng = random.Random(199)
    for _ in range(20000):
        flip = rng.random() < 0.75
        _, _, a, b = module["_scores"](rng, flip)
        assert (a != b) == flip


def test_edit_keeps_real_changes_on_either_side():
    rng = random.Random(3)
    for flip in (True, False):
        edits = {module["_edit"](rng, 4, range(9), lambda x: x // 3, flip) for _ in range(200)}
        assert edits == ({0, 1, 2, 6, 7, 8} if flip else {3, 5})


def test_repeated_phrases():
    rng = random.Random(122)
    counts = Counter()
    for i in range(1200):
        _, text, _, _ = generate(rng, i, i % 4 != 0)
        words = text.lower().split()
        counts.update(set(zip(*(words[j:] for j in range(8)))))
    print(counts.most_common(12))
    assert counts.most_common(1)[0][1] < 150
