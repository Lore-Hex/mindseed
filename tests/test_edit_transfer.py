# SPDX-License-Identifier: Apache-2.0
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import score_transfer as transfer


def test_sparse_edit_with_and_without_correct_suggestion():
    h = np.random.default_rng(991).normal(size=(32, 64))
    target = np.zeros(64)
    target[[47, 52]] = 1.125, -0.81
    y = h @ target
    for first in (None, 47, 52):
        np.testing.assert_allclose(transfer.support(h, y, first), target, atol=1e-9)
    assert transfer.support(h, y, 53) is None
    assert transfer.support(h, y + h[:, 17]) is None
    assert transfer.support(h, y + np.arange(len(y))) is None


def test_ambiguous_and_unobservable():
    h = np.eye(8)
    assert not transfer.support(h, np.zeros(8)).any()
    h[:, 7] = -h[:, 3]
    assert transfer.support(h, h[:, 3]) is None
    h[:, 7] = 0
    assert transfer.support(h, h[:, 0]) is None


@pytest.mark.parametrize("activation", ["relu", "tanh", "silu"])
def test_no_grading_data_needed(activation):
    (h, y), (held, w, expected) = transfer.task(
        np.random.default_rng(501), activation, (21, 48, 80), 2
    )
    delta = np.column_stack([transfer.support(h, row) for row in y.T])
    assert np.count_nonzero(np.abs(delta) > 1e-7) == 4
    assert not delta[:, np.linalg.norm(y, axis=0) < 1e-10].any()
    np.testing.assert_allclose(held @ (w + delta), expected, atol=1e-7)


def test_greedy_abstains_outside_support():
    pytest.importorskip("torch")
    h = np.eye(16)
    assert transfer.greedy(h, h[:, :3].sum(1), None) is None
    assert not transfer.greedy(h, np.zeros(16), None).any()
    np.testing.assert_allclose(transfer.greedy(h, h[:, 5], None), h[:, 5])


def test_edit_uses_only_tied_answer_rows_and_is_reversible(monkeypatch):
    torch = pytest.importorskip("torch")
    import openwsp_facts as facts

    class Subject:
        def __init__(self):
            self.embed = torch.nn.Embedding(5, 4)
            self.embed.weight.data.zero_()

        def get_input_embeddings(self):
            return self.embed

        get_output_embeddings = get_input_embeddings

    monkeypatch.setattr(facts, "calibration", lambda *_: [([], 2), ([], -1)])
    monkeypatch.setattr(facts, "features", lambda *_: (torch.eye(4)[:2], None))
    subject = Subject()
    with torch.inference_mode():
        tokens, original, info = facts.edit(subject, None, [], "base")
        assert tokens.tolist() == [2]
        assert info["passes"] == 2
        assert subject.embed.weight[2, 0] > 0
        assert subject.embed.weight.count_nonzero() == 1
        subject.embed.weight.index_copy_(0, tokens, original)
        assert not subject.embed.weight.count_nonzero()


def test_reject_unknown_inputs(tmp_path):
    pytest.importorskip("torch")
    import openwsp_facts as facts

    task = tmp_path / "unrecognized.json"
    task.write_text("{}")
    with pytest.raises(ValueError, match="unrecognized"):
        facts.facts_from_task(task)
