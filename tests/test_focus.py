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


@pytest.fixture
def focus():
    pytest.importorskip("sentencepiece")
    import assemble_focus

    return assemble_focus


def test_focus_whole_records(focus):
    old = np.array([1, 77, 99, 2], dtype="<i2")
    new = np.array([1, 78, 98, 2], dtype="<i2")
    label = [1, 42, gpu.VOCAB + 8, gpu.VOCAB + 2]
    data = np.array([[[2, *old, *label], [2, *label, *old]]], dtype="<i2")
    counts = np.array([[8, 8]])
    original = data.copy()
    edits = {hashlib.sha256(old).digest(): new}
    focus.apply(data, counts, edits)
    assert not edits and np.array_equal(data[0, 1], original[0, 1])
    [(left, right)] = audit_focus.changed(original, data, counts)
    assert np.array_equal(left, old) and np.array_equal(right, new)
    with pytest.raises(ValueError, match="weight"):
        data[0, 0, 7] -= gpu.VOCAB
        list(audit_focus.changed(original, data, counts))


def test_block_corrupt_or_truncated_swaps(focus):
    data = np.array([[[2, 1, 20, 35, 2]]], dtype="<i2")
    digest = hashlib.sha256(data[0, 0, 1:]).digest()
    for n, ids in [
        (4, [1, 3, 2]),
        (4, [1, 2, 5, 2]),
        (4, [1, 5, gpu.VOCAB, 2]),
        (3, [1, 20, 39, 2]),
    ]:
        with pytest.raises(ValueError, match="invalid"):
            focus.apply(data.copy(), np.array([[n]]), {digest: np.array(ids)})
    split = np.array([[[2, 1, 20], [20, 35, 2]]], dtype="<i2")
    edits = {digest: np.array([1, 3, 5, 2])}
    focus.apply(split, np.array([[2, 2]]), edits)
    assert digest in edits
    drift = split.copy()
    drift[0, 0, 2] = 99
    with pytest.raises(ValueError, match="whole record"):
        list(audit_focus.changed(split, drift, np.array([[2, 2]])))


def test_teacher_cannot_add_an_unsupported_claim(focus, monkeypatch):
    src = "Increasing pressure changes boiling temperatures because molecules require more energy."
    monkeypatch.setattr(focus.focus.screen_blind, "best", lambda text: (90, text))
    row = {"text": src, "score": 4, "language": "en"}
    assert focus.focus.extract(row, "Unrelated subject with no term overlap.") is None
    extracted, *_ = focus.focus.extract(row, src + " This teacher-only claim is false.")
    assert extracted == src
    assert focus.CLUTTER.search("File size: 18 KB. Download file.")
    pairs = np.ones((6, 6), dtype=bool)
    ids = np.array([1, *([3] * 96), *([4] * 18), 2])
    assert focus.unsupported(ids, pairs) == (0, 0)
    pairs[4, 4] = False
    mean, peak = focus.unsupported(ids, pairs)
    assert mean < 155 and peak == 17


def test_focus_pins():
    doc = json.loads((ROOT / "data/focus1b/inputs.json").read_bytes())
    audit = json.loads((ROOT / "data/focus1b/audit.json").read_bytes())
    assert gpu.FOCUS in gpu.BOOT_RECIPES
    assert doc["previous"] == gpu.PUBLIC_RANKS[gpu.BOUNDARY]
    key = gpu.public_root(gpu.FOCUS)
    assert gpu.RANK_PINS[key] == doc["run"]["sha256"] == audit["rank_sha256"]
    assert gpu.trial_shape(gpu.FOCUS) == gpu.trial_shape(gpu.BOUNDARY)
    assert gpu.trial_train_limit(gpu.FOCUS) == gpu.trial_train_limit(gpu.BLIND) == 300
    assert gpu.trial_train_limit(gpu.BOUNDARY) == 360
    assert gpu.trial_budget(gpu.FOCUS) == doc["run"]["targets"] == audit["targets"] == 10**9
    assert doc["run"]["marked"] == audit["marked"] == 3_423_665
    assert doc["run"]["distinct_windows"] == 976_563
    assert doc["records"] == audit["records"]
    assert doc["replaced"]["tutorial"] + doc["replaced"]["faq"] == audit["replacement_targets"]
    assert audit["before"]["blocks"] == audit["after"]["blocks"]
