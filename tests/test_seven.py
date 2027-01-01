# SPDX-License-Identifier: Apache-2.0
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import score_seven as s


def test_prompts_keep_answers_out_of_context():
    row = {"article": "A film.", "question": "Who made it?", "options": list("abcd"), "answer": "B"}
    assert s.example("race-m", row) == ("Article:\nA film.\nQ: Who made it?\nA:", list("abcd"), 1)
    assert s.example("lambada", {"text": "She chose the blue mug"}) == (
        "She chose the blue",
        ["mug"],
        0,
    )
    row = {
        "activity_label": "Drink",
        "ctx_a": "Water.",
        "ctx_b": "a man",
        "endings": ["[foo] sips"],
        "label": "0",
    }
    # lm-eval removes the bracketed tag *after* stripping outer spaces.
    assert s.example("hellaswag", row) == ("Drink: Water. A man", [" sips"], 0)


def test_flip_changes_only_premise_and_label():
    text = "Q: Jo lies. Pat says Jo lies. Lee says Pat tells the truth. Does Lee tell the truth?"
    result = s.reasoning.flip(text)
    assert result == text.replace("Jo lies", "Jo tells the truth", 1)
    assert s.reasoning.flip(result) == text
    assert s.example("lies-flipped", {"input": text, "target": "Yes"})[-1] == 1
    with pytest.raises(ValueError):
        s.reasoning.flip(text.replace("says Pat", "says Jo"))


def test_rank_by_prior_or_mean_not_sum():
    work = ([([1, 2], 1), ([1, 2, 3, 4], 1)], [], [0, 2], [1], 0)
    values = np.array([-2.0, -4.0])
    assert s.grade("piqa", work, values)["correct"] == 1
    assert s.grade("race-m", work, values, np.array([-1.0, -5.0]))["correct"] == 1
    assert s.grade("race-m", work, values, np.array([-2.0, -2.0]))["correct"] == 0
    with pytest.raises(ValueError):
        s.grade("race-m", work, values)
    with pytest.raises(ValueError):
        s.grade("piqa", work, np.array([np.nan, -2.0]))


def test_equal_truncation_and_variable_arc():
    class Tok:
        def encode(self, text, *, add_bos):
            return [1] + list(map(ord, text))

    row = {
        "article": "x" * 1500,
        "question": "Read?",
        "options": ["x", "x x", "x x x", "x x x x"],
        "answer": "D",
    }
    enc, _, _, _, count = s.prepare(Tok(), "race-h", [row])
    assert count == 1 and max(len(seq) for seq, _ in enc) == 1025
    assert len({tuple(seq[:n]) for seq, n in enc}) == 1
    assert all(seq[0] == 1 and seq[n - 2 : n] == [65, 58] for seq, n in enc)
    for omit in ("question", "article"):
        seq, n = s.prepare(Tok(), "race-m", [row], omit=omit)[0][0]
        assert row[omit] not in "".join(map(chr, seq[1:n]))
    with pytest.raises(ValueError):
        s.prepare(Tok(), "piqa", [], omit="question")
    rows = [
        {
            "question": "Test",
            "choices": {"label": list("ABCDE"[:n]), "text": list("abcde"[:n])},
            "answerKey": "C",
        }
        for n in [3, 4, 5]
    ]
    assert s.prepare(Tok(), "arc-easy", rows)[2] == [0, 3, 7, 12]


def test_all_subtokens_must_win():
    torch = pytest.importorskip("torch")

    def predict(ids):
        return torch.nn.functional.one_hot((ids + 1) % 8, 8).float()

    values = s.science.score_continuations(
        predict, [([1, 2, 3], 1), ([1, 2, 4], 1), ([1, 3, 4], 1)], "cpu", greedy=True
    )
    assert values.tolist() == [1, 0, 0]


def test_shared_prefix_matches_full_causal_scores():
    torch = pytest.importorskip("torch")
    from mindseed.train import Decoder

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        model = Decoder((32, 2, 4, 64, 128, 128), 128).eval()
    rows = [([1, 2, 3, 4, 5, 6, 7, i, 11, 12], 7 + i % 3) for i in range(75)] + [
        ([1, 3, 2, 4, 5, 8], 5),
        ([2, 2, 3, 5], 2),
    ]
    scores = s.race_scores(model, rows, "cpu", block=4)
    reference = s.science.score_continuations(model, rows, "cpu", batch=8)
    np.testing.assert_allclose(scores, reference, atol=1e-5)
