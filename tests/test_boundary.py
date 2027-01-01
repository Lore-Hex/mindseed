# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bench_8gpu as gpu


def test_boundary_public_exchange():
    doc = json.loads((ROOT / "data/boundary1b/inputs.json").read_bytes())
    anchor = json.loads((ROOT / "data/anchor1b/inputs.json").read_bytes())
    assert doc["previous"] == gpu.PUBLIC_RANKS[gpu.ANCHOR]
    assert doc["run"]["name"] == gpu.BOUNDARY and gpu.BOUNDARY in gpu.BOOT_RECIPES
    assert gpu.RANK_PINS[gpu.public_root(gpu.BOUNDARY)] == doc["run"]["sha256"]
    for k in ("targets", "marked", "distinct_windows"):
        assert doc["run"][k] == anchor["run"][k]
    assert not doc["sections"]["select"]
    for k in ("reduced", "boosted"):
        assert sum(x.get(k, 0) for x in doc["sections"].values()) == 19148


def test_only_matched_record_targets_change():
    pytest.importorskip("sentencepiece")
    import assemble_boundary as b

    m = gpu.VOCAB
    pos = np.array([1, 12, 10, 11, 15, 2], dtype="<i2")
    neg = np.array([1, 20, m + 7, m + 8, m + 9, m + 2], dtype="<i2")
    other = neg.copy()
    other[1] += 1
    ids = np.array([[np.r_[2, pos, neg], np.r_[m + 2, other, np.zeros(6)]]], dtype="<i2")
    edits = {hashlib.sha256(r).digest(): (-4, -3, -2, -1) for r in (pos, neg)}
    before = ids.copy()
    b.apply(ids, np.array([[12, 6]]), edits)
    assert not edits
    assert np.array_equal(ids % m, before % m)
    assert np.array_equal(ids[0, 1], before[0, 1])
    assert ids[0, 0].tolist() == [2, 1, 12, m + 10, m + 11, m + 15, m + 2, 1, 20, 7, 8, 9, 2]
    with pytest.raises(ValueError, match="padding"):
        b.apply(before, np.array([[11, 6]]), {hashlib.sha256(neg).digest(): (-4, -3, -2, -1)})


def test_long_span_errors_distinguish_partial_from_wrong():
    from reading_lengths import longer_answers

    gold = {("central", "train", "station")}
    out = [
        "The central train station",
        "train station",
        "central train station building",
        "central bus station",
        "Monday",
        "Not stated.",
        "",
        "central",
    ]
    # The last question has a valid shorter reference, so it isn't in the split.
    assert longer_answers(out, [gold] * 7 + [gold | {("central",)}]) == {
        "correct": 1,
        "shorter_span": 1,
        "longer_span": 1,
        "other_overlap": 1,
        "no_overlap": 1,
        "refused": 1,
        "empty": 1,
    }
