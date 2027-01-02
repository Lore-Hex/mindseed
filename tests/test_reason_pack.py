# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import audit_focus
import bench_8gpu as gpu


def test_reason_pins():
    data = json.loads((ROOT / "data/reason1b/inputs.json").read_bytes())
    assert data["previous"] == gpu.PUBLIC_RANKS[gpu.FOCUS]
    assert data["run"]["sha256"] == gpu.RANK_PINS[gpu.public_root(gpu.REASON)]
    assert gpu.REASON in gpu.BOOT_RECIPES
    assert gpu.trial_shape(gpu.REASON) == gpu.trial_shape(gpu.FOCUS)
    assert gpu.trial_train_limit(gpu.REASON) == 300
    assert gpu.trial_budget(gpu.REASON) == data["run"]["targets"] == 10**9
    assert data["run"]["marked"] == 3_423_665
    assert sum(data["targets"].values()) == 250_000_130


def test_complete_groups_only():
    pytest.importorskip("sentencepiece")
    import assemble_focus as focus

    original = np.array([[[2, 1, 7, 8, 9, 10, 11, 12, 13, 2]]], dtype="<i2")
    counts = np.array([[9]])
    key = hashlib.sha256(original[0, 0, 1:]).digest()
    triple = [1, 10, 2, 1, 42, 2, 1, 8, 2]
    for pos, wrong in ((3, 6), (5, 1), (4, 0), (7, gpu.VOCAB), (8, 9)):
        bad = np.array(triple)
        bad[pos] = wrong
        with pytest.raises(ValueError):
            focus.apply(original.copy(), counts, {key: bad}, allow_multiple=True)
    with pytest.raises(ValueError):
        focus.apply(original.copy(), counts, {key: np.array(triple)})
    edited = original.copy()
    focus.apply(edited, counts, {key: np.array(triple)}, allow_multiple=True)
    assert list(edited[0, 0, 1:]) == triple
    assert len(list(audit_focus.changed(original, edited, counts, allow_multiple=True))) == 1
    with pytest.raises(ValueError):
        list(audit_focus.changed(original, edited, counts))
