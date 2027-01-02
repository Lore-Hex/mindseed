# SPDX-License-Identifier: Apache-2.0
import random
from collections import Counter
from pathlib import Path
from runpy import run_path

import pytest

module = run_path(str(Path(__file__).parents[1] / "scripts" / "hinge_causes.py"))
generate = module["generate"]


@pytest.mark.parametrize("flip", [True, False])
def test_examples(flip):
    rng = random.Random(913)
    families = set()
    seen = set()
    for i in range(15000):
        family, text, first, second = generate(rng, i, flip)
        families.add(family)
        assert text not in seen
        seen.add(text)
        assert (first != second) == flip
        setup, original, revised = text.split("\n\n")
        for paragraph, answer in ((original, first), (revised, second)):
            assert answer.isalpha()
            assert answer.lower() in setup.lower()
            question, response = paragraph.split("? ")
            assert question and response.startswith(answer + ". ")
            assert len(response.split()) >= 12
    assert families == {"route", "vote", "pair", "layer", "first"}


def test_seed_replay():
    a, b = random.Random(43), random.Random(43)
    for i in range(100):
        assert generate(a, i, bool(i % 4)) == generate(b, 50 + i, bool(i % 4))


def test_distribution():
    r = random.Random(67)
    for draw in module["_FAMILIES"]:
        examples = [draw(r, i % 4 != 0)[1] for i in range(1000)]
        lengths = [len(s.split()) for s in examples]
        assert 150 <= min(lengths) <= max(lengths) <= 310
        grams = Counter()
        for s in examples:
            words = s.lower().split()
            grams.update(zip(*(words[i:] for i in range(8))))
        assert grams.most_common(1)[0][1] < 450
