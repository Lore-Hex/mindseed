# SPDX-License-Identifier: Apache-2.0
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import score_science as science


def test_controls_hide_the_right_information():
    row = {
        "support": "   Iron and zinc.",
        "question": "Which metal?",
        "correct_answer": "zinc",
        "distractor1": "iron",
        "distractor2": "tin",
        "distractor3": "gold",
    }
    prompt, choices, label = science.item(row, "sciq")
    assert prompt == "Iron and zinc.\nQuestion: Which metal?\nAnswer:"
    assert label == 3 and choices[label] == "zinc"
    assert "metal" not in science.item(row, "sciq_no_question")[0]
    assert "zinc" not in science.item(row, "sciq_no_passage")[0]
    assert science.literal(row) == ([0, 3], 0.5)
    assert science.literal(dict(row, support="tinted")) == ([], 0.25)


def test_normalize_by_characters_and_count_ties():
    examples = [("", ["x", "long", "z", "q"], 1)] * 2
    scores = np.array([[-1.0, -2.0, -5.0, -5.0], [-1.0, -4.0, -1.0, -3.0]])
    result = science.summarize(examples, scores)
    assert result["acc"]["order"] == "00"
    assert result["acc_norm"]["order"] == "10"
    assert result["acc"]["ties"] == result["acc_norm"]["ties"] == 1


def test_likelihood_matches_independent_prefix_scores():
    torch = pytest.importorskip("torch")

    # Nonuniform logits depending on the full prefix catch reversed shifts,
    # accidental prompt scoring and loss of the final continuation token.
    def model(ids):
        return -(ids.cumsum(1)[:, :, None] % 7 - torch.arange(7)).float().abs()

    rows = [([1, 2, 3], 1), ([1, 3, 5, 0, 2], 4), ([1, 3, 1, 4], 2), ([1] + [5] * 34, 31)]
    expected = []
    for ids, n in rows:
        expected.append(
            sum(
                float(model(torch.tensor([ids[:i]]))[0, -1].log_softmax(-1)[ids[i]])
                for i in range(n, len(ids))
            )
        )
    got = science.likelihoods(model, rows, "cpu", batch=3)
    np.testing.assert_allclose(got[0], expected, rtol=1e-6)
