# SPDX-License-Identifier: Apache-2.0
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bench_8gpu as gpu


def test_clarity_pins():
    spec = json.loads((ROOT / "data/clarity1b/inputs.json").read_bytes())
    assert spec["previous"] == gpu.PUBLIC_RANKS[gpu.BOUNDARY]
    assert spec["run"]["sha256"] == gpu.RANK_PINS[gpu.public_root(gpu.CLARITY)]
    assert gpu.CLARITY in gpu.BOOT_RECIPES
    assert gpu.trial_shape(gpu.CLARITY) == gpu.trial_shape(gpu.BOUNDARY)
    assert gpu.trial_train_limit(gpu.CLARITY) == 300
    assert gpu.trial_budget(gpu.CLARITY) == spec["run"]["targets"] == 10**9
    assert spec["run"]["marked"] == 3_423_665
    assert sum(spec["records"].values()) == spec["slots"]
    assert 0 < spec["changed_tokens"] <= sum(spec["targets"].values())


def test_parent_alignment_and_internal_repetition():
    pytest.importorskip("sentencepiece")
    from assemble_clarity import check_phrase, phrases

    old = np.arange(400, 500, dtype="<u2")
    index = set(phrases(old, 10, 6))
    for start in range(6):
        candidate = np.r_[old[start : start + 15], old[:4]]
        assert check_phrase(candidate, index, set())[0] == "parent_overlap"
    new = np.arange(600, 650, dtype="<u2")
    reason, keys = check_phrase(new, index, set())
    assert not reason and len(keys) == 39
    assert check_phrase(new[5:17], index, set(keys))[0] == "repeated_phrase"
    assert check_phrase(np.tile(new, 2), index, set())[0] == "repeated_phrase"
    assert check_phrase(new + 1, index, set())[0] is None
