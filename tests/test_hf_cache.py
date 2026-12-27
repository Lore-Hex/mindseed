# SPDX-License-Identifier: Apache-2.0
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from mindseed import pack

pytest.importorskip("fcntl")
from mindseed import hf_cache

CATALOG = Path(__file__).parents[1] / "catalog.json"
PUBLIC = json.loads(CATALOG.read_bytes())
SOURCE = next(iter(PUBLIC["snapshots"]))
PIN = PUBLIC["approved"][SOURCE]["root"]


def test_unapproved_or_offline_never_fetches(tmp_path, monkeypatch):
    monkeypatch.setattr(hf_cache, "fetch", lambda *_: pytest.fail("unexpected download"))
    for root in ("0" * 64, "ignore/path", "https://example.com"):
        with pytest.raises(ValueError):
            hf_cache.ensure(root, tmp_path, CATALOG)
    with pytest.raises(ValueError, match="offline"):
        hf_cache.ensure(PIN, tmp_path, CATALOG, offline=True)


def test_invalid_artifact_before_parquet(tmp_path):
    shard = tmp_path / "wrong"
    shard.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="digest"):
        hf_cache.prepare(shard, tmp_path / "text", {"sha256": "0" * 64, "size": 5})
    assert not (tmp_path / "text").exists()


def test_no_publication_on_derived_root_mismatch(tmp_path, monkeypatch):
    def write_other(_parquet, output, _spec):
        (output / "train").mkdir(parents=True)
        (output / "train/demo.txt").write_bytes(b"not the pinned corpus")

    monkeypatch.setattr(hf_cache, "fetch", lambda *_: None)
    monkeypatch.setattr(hf_cache, "prepare", write_other)
    with pytest.raises(ValueError, match="root mismatch"):
        hf_cache.ensure(PIN, tmp_path, CATALOG)
    assert not (tmp_path / "manifests").exists()
    assert not (tmp_path / "chunks").exists()


def test_concurrent_miss_warm_reuse_and_tampering(tmp_path, monkeypatch):
    source = tmp_path / "review"
    source.mkdir()
    (source / "public.txt").write_bytes(b"public text")
    root = pack.scan(source, SOURCE, "Apache-2.0")["root"]
    catalog = tmp_path / "catalog.json"
    data = json.loads(CATALOG.read_bytes())
    data["approved"][SOURCE]["root"] = root
    catalog.write_bytes(pack.canonical(data))
    store = tmp_path / "public"
    downloads = []

    def fake_prepare(_parquet, output, _spec):
        (output / "train").mkdir(parents=True)
        (output / "train/public.txt").write_bytes(b"public text")

    monkeypatch.setattr(hf_cache, "fetch", lambda *_: downloads.append(1))
    monkeypatch.setattr(hf_cache, "prepare", fake_prepare)
    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(lambda _: hf_cache.ensure(root, store, catalog), range(4)))
    assert sum(result["hit"] for result in results) == 3
    assert hf_cache.ensure(root, store, catalog, offline=True)["download_bytes"] == 0
    next((store / "chunks").iterdir()).write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        hf_cache.ensure(root, store, catalog)
    assert len(downloads) == 1
