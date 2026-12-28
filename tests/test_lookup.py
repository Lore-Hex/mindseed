# SPDX-License-Identifier: Apache-2.0
import io
import json
import sqlite3
import sys
from pathlib import Path

import pytest

from mindseed import cli, local, lookup, pack

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def library(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    base = tmp_path / "drive"
    m = pack.pack(ROOT / "examples/base", base, "demo", "Apache-2.0", cli.bundle_source)
    return base, m


def test_usb_lookup_stdin_and_notes_stay_separate(library, capsys, monkeypatch):
    base, m = library
    assert (base / "src/mindseed/lookup.py").is_file()
    args = ["lookup", str(base), "--delta", str(ROOT / "examples/delta")]
    assert cli.main(args) == 1
    assert "expect-root" in capsys.readouterr().err
    monkeypatch.setattr(sys, "stdin", io.StringIO("What is the signal word at Indigo Jetty?\n"))
    assert cli.main([*args, "--expect-root", m["root"], "--cache-index"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["root"] == m["root"] and not result["base"]
    assert "tangerine" in result["notes"][0]["text"]
    index, = local.cache_dir().glob("*.sqlite")
    assert b"tangerine" not in index.read_bytes()
    assert not local.build_ids(local.cache_dir())
    assert not lookup.lookup(base, m, "Indigo Jetty", persist=True)["base"]


def test_lookup_exact_offsets_across_blocks_and_long_lines(tmp_path, monkeypatch):
    monkeypatch.setattr(pack, "CHUNK", 53)
    source, folder = tmp_path / "text", tmp_path / "out"
    source.mkdir()
    data = ("h" * 52 + "\u00e9\r\n" + "a " * 506 + "isotope \u2603 particle " + "b " * 530 +
            "\nFinal caf\u00e9").encode()
    (source / "paper.txt").write_bytes(data)
    m = pack.pack(source, folder, "lesson", "Apache-2.0")
    for q in ("isotope particle", "final cafe"):
        result = lookup.lookup(folder, m, q, delta=source)
        assert result["base"] == result["notes"] and result["base"]
        for hit in result["base"]:
            assert hit["file"] == "paper.txt"
            assert data[hit["start"]:hit["end"]] == hit["text"].encode()
    assert result["base"][0]["end"] == len(data)


def test_lookup_on_pinned_store_rechecks_text(library, tmp_path):
    base, m = library
    store = tmp_path / "store"
    pack.warm(base, store, m["root"])
    args = cli.parser().parse_args(["lookup", m["root"], "--store", str(store),
                                    "--cache-index", "--query", "Copper Cove"])
    assert "lantern" in cli.execute(args)["base"][0]["text"]
    for path in (store / "chunks").iterdir():
        path.write_bytes(b"not the original source")
    with pytest.raises(ValueError, match="zstd|integrity"):
        cli.execute(args)


def test_lookup_checks_index_root_offsets_and_terms(library):
    base, m = library
    for q in ("", "who is the?", "a"*513, " ".join(map(str, range(25)))):
        with pytest.raises(ValueError):
            lookup.lookup(base, m, q)
    assert not lookup.lookup(base, m, 'Copper OR "notpresent" *')["base"]
    assert not list(local.cache_dir().iterdir())
    lookup.lookup(base, m, "copper", persist=True)
    index, = local.cache_dir().glob("*.sqlite")
    db = sqlite3.connect(index)
    try:
        with db:
            db.execute("UPDATE refs SET start=-1")
        with pytest.raises(ValueError, match="offset"):
            lookup.lookup(base, m, "copper", persist=True)
        with db:
            db.execute("UPDATE identity SET root='changed'")
        with pytest.raises(ValueError, match="root"):
            lookup.lookup(base, m, "copper", persist=True)
    finally:
        db.close()
