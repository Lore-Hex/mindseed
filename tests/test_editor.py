# SPDX-License-Identifier: Apache-2.0
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip("torch")
pytest.importorskip("gguf")
pytest.importorskip("sentencepiece")

import prepare_editor as prep
import score_editor as edit


def test_readout_patch_roundtrip():
    rng = np.random.default_rng(8)
    for prompt, answer, _ in itertools.islice(prep.patch_rows(rng), 256):
        lines = prompt.splitlines()
        h = np.array([list(map(int, s.split()[1:])) for s in lines[1:9]])
        target = np.array(list(map(int, lines[9].split()[1:])))
        assert edit.parse(answer) == edit.arithmetic(h, target)
    for invalid in ("add -1 3", "add 8 2", "add 1 0", "add 2 4", "add 2 2;"):
        assert edit.parse(invalid) is None


def test_two_edits_and_preservation():
    rng = np.random.default_rng(131)
    for _ in range(32):
        cases, params, inputs, expected = edit.network(rng)
        assert not ((inputs @ params)[:, :2] == expected[:, :2]).all(0).any()
        for row, (h, target, cols) in enumerate(cases):
            index, gain = edit.arithmetic(h, target)
            params[cols[index], row] += gain
        assert np.array_equal(inputs @ params, expected)


def test_only_one_repair():
    class Clear:
        def matches(self, text):
            return False

    rows = prep.repairs(np.random.default_rng(11), Clear(), set())
    for question, answer, _ in itertools.islice(rows, 8):
        import re

        size = int(re.search(r"of (\d+) ReLU", question)[1])
        cols = [f"W2[0][{i}]" for i in range(size)] + ["b2[0]"]
        options = [f"{col}={value}" for col in cols for value in range(-2, 3)]
        solutions = []
        for option in options:
            row = {"prompt": question, "task": "repair_output", "answer": option,
                   "n_inputs": int(question.split()[4]), "n_hidden": size}
            if prep.score.correct(row, option):
                solutions.append(option)
        assert solutions == [answer]
