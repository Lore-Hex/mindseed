# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bench_8gpu as gpu


def test_hinge_pins_and_distribution():
    folder = ROOT / "data/hinge1b"
    spec = json.loads((folder / "inputs.json").read_bytes())
    audit = json.loads((folder / "audit.json").read_bytes())
    assert spec["run"]["sha256"] == gpu.RANK_PINS[gpu.public_root(gpu.HINGE)]
    assert spec["previous"] == gpu.PUBLIC_RANKS[gpu.BOUNDARY]
    assert gpu.HINGE in gpu.BOOT_RECIPES
    assert gpu.trial_shape(gpu.HINGE) == gpu.trial_shape(gpu.BOUNDARY)
    assert gpu.trial_train_limit(gpu.HINGE) == 300
    assert gpu.trial_budget(gpu.HINGE) == spec["run"]["targets"] == audit["targets"] == 10**9
    assert audit["marked"] == 3_423_665
    assert audit["exchange_sha256"] == spec["exchange_sha256"]
    assert audit["replacement_targets"] == sum(spec["targets"].values()) <= 8_000_337
    assert audit["records"] == spec["slots"] == spec["diversity"]["documents"] + 1
    assert spec["targets"]["repair"] == 337
    families = set()
    for name, source in spec["sources"].items():
        assert (
            source["generator_sha256"]
            == hashlib.sha256((ROOT / "scripts" / f"{name}.py").read_bytes()).hexdigest()
        )
        assert sum(source["family_tokens"].values()) == spec["targets"][name]
        assert sum(source["families"].values()) == spec["records"][name]
        for family, n in source["families"].items():
            families.add(family)
            assert n >= 100 and source["changed"][family] == n - n // 4
            assert source["family_tokens"][family] <= 8_000_000 // 9
    assert len(families) == 9
    assert families.isdisjoint({"booking_window", "layer"})


def test_dedup_and_saturation():
    pytest.importorskip("sentencepiece")
    import assemble_hinge as h

    d = h.Diversity()
    doc = [str(i) for i in range(100)]
    assert d.reject(doc) is None
    assert d.reject(doc) == "duplicate"
    assert d.reject(doc + ["new"]) == "similar"
    other = [str(j) for j in range(100, 200)]
    d.freq.update(dict.fromkeys(h.word_grams(other), 16))
    assert d.reject(other) == "boilerplate"
    assert len(d.seen) == 1
