# SPDX-License-Identifier: Apache-2.0
import gzip
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import audit_edit_policy as audit
import verify_edit_release as release


def test_release_reader_checks_hash_and_count(tmp_path):
    path = tmp_path / "records.jsonl.gz"
    raw = gzip.compress(b'{"prompt":"p","answer":"a"}\n')
    path.write_bytes(raw)
    entry = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw), "rows": 1}
    assert release.verify(tmp_path, {"records": entry}) == 1
    with pytest.raises(ValueError, match="row count"):
        release.verify(tmp_path, {"records": {**entry, "rows": 2}})
    path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(ValueError, match="SHA-256"):
        release.verify(tmp_path, {"records": entry})


def test_decision_signature_preserves_zero_and_budget():
    def sig(width, n, budget):
        return audit.signature(audit.State("facts", width, n, budget).prompt())

    assert sig(1, 3, 4) == sig(5, 7, 4)
    assert sig(1, 0, 4) != sig(1, 3, 4)
    assert sig(1, 3, 2) != sig(1, 3, 3)


def test_archived_boundary_scores_match_reference():
    manifest = json.loads(release.MANIFEST.read_text())
    report = json.loads((ROOT / "data/editing/scores/boundary-policy.json").read_text())
    assert report["training_records"] == manifest["commands"]["rows"]
    assert (
        report["diagnostic_signatures"] == report["diagnostic_signatures_also_in_training"] == 114
    )
    cases = report["cases"]
    assert cases.keys() == audit.boundary_states(1100, 80).keys()
    for name, case in cases.items():
        assert case["train_count_without_sizes"] == case["diagnostic_count_without_sizes"] == 0
        assert len(case["predictions"]) == 32
        for i in range(32):
            state = audit.boundary_states(1100 + i, 80 + i)[name]
            assert case["expected"] == audit.teacher(state)
        assert case["correct"] == case["predictions"].count(case["expected"])
    assert sum(c["correct"] for c in cases.values()) == 127
