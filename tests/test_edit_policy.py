# SPDX-License-Identifier: Apache-2.0
import itertools
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import edit_policy as policy


def test_training_labels_and_shape_exclusion():
    examples = list(itertools.islice(policy.demonstrations(58391), 4096))
    assert {label for _, label, _ in examples} == {
        "greedy",
        "search",
        "sample",
        "fit",
        "refine",
        "accept",
        "cancel",
    }
    for prompt, _, _ in examples:
        assert all(f"width {n}," not in prompt for n in (64, 128, 256, 576, 896))
        assert "observations 12." not in prompt and "observations 32." not in prompt


def test_pack_whole_sequences():
    pytest.importorskip("torch")
    pytest.importorskip("gguf")
    pytest.importorskip("sentencepiece")
    import prepare_editor

    stream = itertools.cycle([list(range(44)), list(range(45))])
    fit = prepare_editor.fit_calls(stream, 4096)
    assert sum(len(row) for row in fit) == 4096
    assert all(len(row) in (44, 45) for row in fit)
    with pytest.raises(ValueError, match="exact"):
        prepare_editor.fit_calls(itertools.repeat([1, 2]), 11)


def test_network_requires_valid_verified_proposal_and_commit():
    pytest.importorskip("torch")
    import score_policy

    h = np.eye(12)
    y = h[:, 4] + h[:, 5]
    for seq in (["accept"], ["unexpected"], ["greedy", "search"], ["search", "cancel"]):
        actions = iter(seq)
        assert score_policy.repair(h, y, lambda states, seq=actions: [next(seq)], Counter()) is None

    def teacher(states):
        return [policy.teacher(s) for s in states]

    np.testing.assert_allclose(score_policy.repair(h, y, teacher, Counter()), y)
    assert score_policy.repair(h, y + h[:, 6], teacher, Counter()) is None


def test_lm_rejects_and_restores_even_after_first_change(monkeypatch):
    torch = pytest.importorskip("torch")
    import openwsp_facts as facts

    class Subject:
        def __init__(self):
            self.table = torch.nn.Embedding(5, 4)
            self.table.weight.zero_()

        def get_input_embeddings(self):
            return self.table

        get_output_embeddings = get_input_embeddings

    monkeypatch.setattr(facts, "calibration", lambda *_: [([], 2), ([], -1)])
    monkeypatch.setattr(facts, "features", lambda *_: (torch.eye(4)[:2], None))
    monkeypatch.setattr(facts, "replay_states", lambda *_: torch.eye(4))
    with torch.inference_mode():
        subject = Subject()
        subject.table.weight[0, 0] = 3
        original = subject.table.weight.clone()
        for sequence in (
            ["sample", "fit", "cancel"],
            ["accept"],
            ["fit"],
            ["sample", "fit", "invalid"],
        ):
            commands = iter(sequence)
            _, _, info = facts.edit(
                subject, None, [("key", "value")], "controller", lambda states, seq=commands: [next(seq)]
            )
            assert not info["accepted"] and torch.equal(subject.table.weight, original)
        _, _, info = facts.edit(
            subject,
            None,
            [("key", "value")],
            "controller",
            lambda states: [policy.teacher(s) for s in states],
        )
        assert info["accepted"] and info["passes"] <= 50
        assert subject.table.weight[2, 0] > original[2, 0]
        assert [row["action"] for row in info["calls"]] == ["sample", "fit", "refine", "accept"]
