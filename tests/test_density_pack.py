# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import fetch_density as source


def test_sources_are_distinct_training_files():
    assert len(source.INPUTS) == len({s["sha256"] for s in source.INPUTS.values()}) == 26
    for key, record in source.INPUTS.items():
        prefix, row = source.metadata(key)
        assert prefix.split("/resolve/")[1].split("/")[0] in {
            "3ba9d605774198c5868892d7a8deda78031a781f",
            "5feaf2fd3ffca7c237fc38d1861bc30365d48ffa",
        }
        assert row["path"].startswith("train-") and row["path"].endswith(".parquet")
        assert len(bytes.fromhex(record["sha256"])) == 32


def test_density_pins_and_budget():
    import bench_8gpu as gpu

    manifest = json.loads((ROOT / "data/density1b/inputs.json").read_bytes())
    assert manifest["previous"] == gpu.PUBLIC_RANKS[gpu.BOUNDARY]
    assert manifest["run"]["sha256"] == gpu.RANK_PINS[gpu.public_root(gpu.DENSITY)]
    assert gpu.DENSITY in gpu.BOOT_RECIPES
    assert gpu.trial_shape(gpu.DENSITY) == gpu.trial_shape(gpu.BOUNDARY)
    assert gpu.trial_train_limit(gpu.DENSITY) == 300
    assert gpu.trial_budget(gpu.DENSITY) == manifest["run"]["targets"] == 10**9
    assert manifest["run"]["marked"] == 3_423_665
    assert manifest["slots"] <= sum(manifest["records"].values()) <= 2 * manifest["slots"]
    assert 0 < manifest["changed_tokens"] <= sum(manifest["targets"].values()) < 380_001_024
    assert set(manifest["sources"]) == set(manifest["records"]) == set(source.INPUTS)
    selectors = [
        hashlib.sha256((ROOT / "scripts" / f"{name}_lessons.py").read_bytes()).hexdigest()
        for name in ("density", "clarity")
    ]
    for key, meta in manifest["sources"].items():
        assert meta["source"] == source.INPUTS[key]["sha256"]
        assert meta["selector"] == selectors
        assert 0 < manifest["records"][key] <= meta["rows"] - meta["rejected"]["no_lesson"]
        assert 0 < manifest["targets"][key] <= meta["tokens"]


def test_exact_parent_index_matches_exhaustive_search():
    pytest.importorskip("sentencepiece")
    from assemble_density import ParentIndex

    index = ParentIndex()
    rng = np.random.default_rng(78458)
    source = rng.integers(3, 8100, size=127, dtype="<u2")
    other = source.copy()
    other[:24] = 18
    other[34:] = 94
    actual = set()
    for doc in (source, other):
        index.add(doc)
        actual.update(doc[i : i + 15].tobytes() for i in range(len(doc) - 14))
    assert index.extra
    for doc in (source, other):
        for n in (10, 14, 15, 16, 32):
            for i in range(len(doc) - n + 1):
                candidate = np.r_[np.uint16(8120), doc[i : i + n], np.uint16(8120)]
                assert index.matches(candidate) == any(
                    candidate[j : j + 15].tobytes() in actual for j in range(len(candidate) - 14)
                )


def test_partial_does_not_become_verified_without_matching_hash(tmp_path, monkeypatch):
    h = hashlib.sha256(b"abc").hexdigest()
    meta = {"sha256": h, "bytes": 3, "path": "test"}
    f = tmp_path / (h + ".part")
    f.write_bytes(b"bad")
    with pytest.raises(ValueError):
        source.fetch(tmp_path, meta, base="https://invalid.example")
    assert not f.with_suffix(".parquet").exists()
    f.write_bytes(b"a")

    def complete(cmd, **kwargs):
        assert cmd[-2:] == ["--continue-at", "-"]
        with f.open("ab") as fh:
            fh.write(b"bc")
        return source.subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(source.subprocess, "run", complete)
    assert source.fetch(tmp_path, meta, base="https://invalid.example").read_bytes() == b"abc"


def test_whole_records_and_weakest_destination_first():
    pytest.importorskip("sentencepiece")
    from assemble_density import Fit

    fit = Fit({700: [(610, 0, "strong"), (124, 1, "weak")], 800: [(310, 2, "long")]})
    a, b, c = (np.zeros(n, dtype="<u2") for n in (350, 450, 700))
    assert not fit.match(350)
    assert fit.place((a,), 0) is None
    assert fit.reserved == 350
    assert fit.match(450) == 800
    key, group = fit.place((b,), fit.match(450))
    assert key == "long" and group[0][0] is a and group[1][0] is b
    assert not fit.match(450) and not fit.reserved
    assert fit.place((c,), fit.match(700))[0] == "weak"
    assert fit.place((c,), fit.match(700))[0] == "strong"
    assert not fit.match(700)


def test_candidate_order_and_receipts(tmp_path, monkeypatch):
    pytest.importorskip("sentencepiece")
    import assemble_density as build
    from prepare_density import INDEX, digest, selector

    monkeypatch.setattr(build.prep, "INPUTS", {k: {"sha256": k} for k in "ab"})
    for k, score in zip("ab", (20, 25)):
        np.array([(score, 3, 4, 0), (32, 6, 3, 4)], dtype=INDEX).tofile(tmp_path / f"{k}.idx")
        np.array([1, 50, 33, 2, 1, 40, 2], dtype="<u2").tofile(tmp_path / f"{k}.u16")
        info = {
            "source": k,
            "selector": selector(),
            "candidates": 2,
            "tokens": 7,
            "idx": digest(tmp_path / f"{k}.idx"),
            "u16": digest(tmp_path / f"{k}.u16"),
        }
        (tmp_path / f"{k}.json").write_text(json.dumps(info))
    assert [(key, row, len(ids)) for ids, key, row, _ in build.ranked(tmp_path, {})] == [
        ("a", 6, 3),
        ("b", 6, 3),
        ("b", 3, 4),
        ("a", 3, 4),
    ]
    (tmp_path / "b.idx").write_bytes(b"bad")
    with pytest.raises(ValueError, match="stale"):
        list(build.ranked(tmp_path, {}))
