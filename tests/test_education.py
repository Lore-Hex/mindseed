# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
from pathlib import Path

import pytest

from mindseed import cli, mix, pack, sizing

REPO = Path(__file__).resolve().parents[1]


def test_budget_plan(tmp_path):
    spec = json.loads((REPO / "data/mix.json").read_bytes())
    assert spec["targets"] == mix.TARGETS
    assert sum(mix.TARGETS.values()) == 1_000_000_000
    spec.update(sha256=spec["roots"], vocab_sha256="0" * 64)
    spec["root"] = pack.digest(pack.canonical(spec))
    (tmp_path / "mix.json").write_bytes(pack.canonical(spec))
    args = ["plan", str(tmp_path), "--mix", "--profile", "124m", "--steps"]
    plan = cli.execute(cli.parser().parse_args([*args, "244141"]))["plan"]
    assert plan["tokens"] == 1_000_000_000
    with pytest.raises(ValueError, match="repeat"):
        cli.execute(cli.parser().parse_args([*args, "244142"]))
    with pytest.raises(ValueError, match="root"):
        mix.load(tmp_path, "0" * 64)
    with pytest.raises(ValueError, match="token cache"):
        mix.verify(tmp_path, spec)


def test_shifted_windows_once_with_tail():
    np = pytest.importorskip("numpy")
    streams = {"a": np.arange(9), "b": np.arange(20, 31)}
    targets = {"a": 8, "b": 10}
    got = []
    for rows, valid in mix.batches(streams, targets, 2, 4, 1):
        for row, n in zip(rows, valid, strict=True):
            got.extend(row[1:n+1].tolist())
            assert all(row[i+1] == row[i] + 1 for i in range(n))
    assert sorted(got) == list(range(1, 9)) + list(range(21, 31))


def test_code_filter(monkeypatch):
    pytest.importorskip("fcntl")
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    import cache_smol

    row = {"text": "pass", "path": "sample.py", "repo_name": "demo",
           "blob_id": hashlib.sha1(b"pass", usedforsecurity=False).hexdigest(),
           "detected_licenses": ["MIT"], "license_type": "permissive"}
    assert cache_smol.permitted(row)
    assert not cache_smol.permitted({**row, "detected_licenses": []})
    assert not cache_smol.permitted({**row, "detected_licenses": ["MIT", "unknown"]})
    assert cache_smol.valid_code(row, ("demo", "sample.py", 4))
    assert not cache_smol.valid_code({**row, "text": "fail"}, ("demo", "sample.py", 4))
    assert not cache_smol.valid_code(row, None)


def test_memory_and_training_are_independent():
    config = sizing.estimate(32, tokens=48_000_000_000, sustained_pf=144, hourly_usd=220.16)
    large = next(r for r in config["profiles"] if r["name"] == "30b-a3b")
    assert large["fits"] and not large["trainer"] and not large["compute_not_ruled_out"]
    assert large["projected_seconds"] == 6000
    assert large["projected_compute_usd"] == pytest.approx(366.9333)
    assert config["required_tokens_s"] == 160_000_000
    assert sizing.estimate(32, 4)["largest_sparse_candidate"] != "30b-a3b"
    assert sizing.estimate(8)["largest_dense_candidate"] == "1b"
    assert sizing.estimate(32, bandwidth=5)["largest_sparse_candidate"] is None
    with pytest.raises(ValueError):
        sizing.estimate(0)
    with pytest.raises(ValueError):
        sizing.estimate(16, overhead=300)
