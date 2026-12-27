# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path

import pytest

from mindseed import cli, local, pack

ROOT = Path(__file__).resolve().parents[1]


def tree(path, files):
    path.mkdir()
    for name, contents in files.items():
        (path / name).write_bytes(contents)
    return path


def test_order_and_boundaries(tmp_path, monkeypatch):
    monkeypatch.setattr(pack, "CHUNK", 5)
    body = "abcdé\n".encode()
    entries = {"c.md": body, "b.py": b"x = 2", "a.txt": body}
    src = tree(tmp_path / "src", entries)
    rev = tree(tmp_path / "rev", dict(reversed(entries.items())))
    dest = tmp_path / "pack"
    m = pack.pack(src, dest, "test", "Apache-2.0")
    assert m == pack.scan(rev, "test", "Apache-2.0")
    assert len(list((dest / "chunks").iterdir())) == 3
    assert b"".join(pack.read_file(dest, m["files"][0])) == body
    for prop in ("source", "license"):
        assert pack.merkle({**m, prop: "different"}) != m["root"]
    with pytest.raises(ValueError, match="mismatch"):
        pack.load(dest / "manifest.json", "0" * 64)
    m["files"][0]["path"] = "../escape.txt"
    m["root"] = pack.merkle(m)
    with pytest.raises(ValueError, match="file entry"):
        pack.validate(m)


def test_64_mib_chunk(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    with (src / "large.txt").open("wb") as f:
        for _ in range(64):
            f.write(b"x" * (1 << 20))
        f.write(b"end")
    m = pack.pack(src, tmp_path / "pack", "test", "Apache-2.0")
    assert [size for _, size in pack.sizes(m["files"][0])] == [67108864, 3]


@pytest.mark.parametrize("bad", [b"\x00", b"\xff", b"\xe2", b""])
def test_reject_nontext_and_empty(tmp_path, bad):
    src = tree(tmp_path / "src", {"f.txt": bad})
    with pytest.raises(ValueError):
        pack.pack(src, tmp_path / "pack", "test", "Apache-2.0")
    assert not (tmp_path / "pack").exists()


def test_skip_hidden_and_refuse_links(tmp_path):
    src = tree(tmp_path / "src", {".hidden.md": b"no", "x.json": b"{}", "z.bin": b"\0"})
    assert [p.name for p in pack.files(src)] == ["x.json"]
    (src / "link.txt").symlink_to(src / ".hidden.md")
    with pytest.raises(ValueError, match="links"):
        pack.scan(src, "test", "Apache-2.0")


def test_pinned_warm_and_corruption(tmp_path):
    base, store = tmp_path / "pack", tmp_path / "store"
    m = pack.pack(ROOT / "examples/base", base, "ms-734k-v1", "Apache-2.0")
    pin = pack.approved_root(base, ROOT / "catalog.json")
    assert m["root"] == pin
    assert pack.warm(base, store, pin) == 2
    assert pack.warm(base, store, pin) == 0
    changed = tmp_path / "changed"
    new = pack.pack(ROOT / "examples/base", changed, "rev2", "Apache-2.0")
    with pytest.raises(ValueError, match="approved"):
        pack.approved_root(changed, ROOT / "catalog.json")
    assert pack.warm(changed, store, new["root"]) == 0
    chunk = next((store / "chunks").iterdir())
    chunk.write_bytes(chunk.read_bytes() + b"bad")
    with pytest.raises(ValueError, match="integrity"):
        pack.warm(base, store, pin)
    chunk.write_bytes(pack.zstd.compress(b"wrong data"))
    with pytest.raises(ValueError, match="integrity"):
        pack.verify(store, m)


def test_delta_dedup_and_identity(tmp_path):
    a = tree(tmp_path / "base", {"a.txt": b"shared"})
    b = tree(tmp_path / "delta", {"b.txt": b"shared", "c.md": b"note", "d.md": b"note"})
    base = pack.scan(a, "test", "Apache-2.0")
    delta = pack.scan(b, "personal", "private")
    assert pack.delta_size(base, delta) == {"raw_bytes": 14, "new_chunks": 1, "new_raw_bytes": 4}
    (b / "c.md").write_bytes(b"edit")
    with pytest.raises(ValueError, match="changed"):
        list(pack.read_file(b, delta["files"][1], raw=True))
    params = {"profile": "demo", "steps": 160, "batch": 4, "accum": 1, "seed": 42,
              "quant": "Q8_0", "device": "cpu", "every": 4}
    recipe = local.plan(base, delta, **params)
    new = pack.scan(b, "personal", "private")
    keys = {local.key(local.plan(base, d, **params)) for d in [None, delta, new]}
    assert len(keys) == 3
    for change in ({"quant": "Q4_0"}, {"steps": 1}, {"delta_every": 2}, {"seed": 1}):
        assert local.key({**recipe, **change}) not in keys


def test_corrupt_owner_cache(tmp_path):
    plan = {"seed": 1}
    key = local.key(plan)
    model = tmp_path / f"{key}.gguf"
    assert local.cached(tmp_path, key) is None
    model.write_bytes(b"test")
    receipt = {"plan": plan, "sha256": pack.digest(b"test")}
    model.with_suffix(".json").write_text(json.dumps(receipt))
    assert local.cached(tmp_path, key) == model
    model.write_bytes(b"oops")
    with pytest.raises(ValueError, match="integrity"):
        local.cached(tmp_path, key)


def test_usb_bundle(tmp_path):
    dest = tmp_path / "drive"
    pack.pack(ROOT / "examples/base", dest, "test", "Apache-2.0", cli.bundle_source)
    names = set()
    for line in (dest / "SHA256SUMS").read_text().splitlines():
        checksum, name = line.split("  ")
        assert local.file_hash(dest / name) == checksum
        names.add(name)
    assert {"mindseed.py", "src/mindseed/train.py", "LICENSE", "NOTICE"} <= names
    assert {"src/mindseed/hosted.py", "src/mindseed/attest.py", "docs/slot.md"} <= names
    assert not {"src/mindseed/api.py", "src/mindseed/slot_worker.py"} & names
    assert not any("leases.py" in n or "hf_cache.py" in n for n in names)
    assert all(Path(n).suffix in {".py", ".md", ".toml", ".lock", ""} for n in names)
    expected = names | {"manifest.json", "SHA256SUMS"}
    for path in dest.rglob("*"):
        if path.is_file() and path.relative_to(dest).as_posix() not in expected:
            assert path.parent == dest / "chunks" and path.suffix == ".zst"


def test_strict_usb_needs_both_pins_and_exact_files(tmp_path):
    drive = tmp_path / "drive"
    m = pack.pack(ROOT / "examples/base", drive, "test", "Apache-2.0", cli.bundle_source)
    sums = local.file_hash(drive / "SHA256SUMS")
    args = ["verify", str(drive), "--usb", "--expect-root", m["root"]]
    with pytest.raises(ValueError):
        cli.execute(cli.parser().parse_args(args))
    check = cli.parser().parse_args([*args, "--expect-sums", sums])
    assert cli.execute(check)["usb"]
    with pytest.raises(ValueError, match="pin"):
        cli.verify_usb(drive, m["root"], "f"*64)
    with pytest.raises(ValueError, match="root"):
        cli.verify_usb(drive, "f"*64, sums)
    extra = drive / "src" / ".extra"
    extra.write_bytes(b"hidden")
    with pytest.raises(ValueError, match="unexpected"):
        cli.execute(check)
    extra.unlink()
    entry = drive / "mindseed.py"
    entry.write_bytes(b"not the pinned launcher")
    with pytest.raises(ValueError, match="source mismatch"):
        cli.execute(check)
    entry.unlink()
    entry.symlink_to(ROOT / "mindseed.py")
    with pytest.raises(ValueError, match="unexpected"):
        cli.execute(check)


def test_cache_inspection_and_short_ids(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    cache = local.cache_dir()
    plan = {"profile": "ms-734k", "tokens": 40, "quant": "Q8_0"}
    digest = local.key(plan)
    model = cache / (digest + ".gguf")
    pack.atomic(model, b"GGUFtest")
    receipt = {"plan": plan, "sha256": local.file_hash(model)}
    pack.atomic(model.with_suffix(".json"), pack.canonical(receipt))
    assert local.inspect_cache("list")["models"][0]["build_id"] == digest
    assert local.inspect_cache("show", digest[:12])["receipt"] == receipt
    assert local.inspect_cache("verify")["hashes_checked"]
    with pytest.raises(ValueError):
        local.resolve_id(cache, digest[:11])
    conflict = cache / (digest[:12] + "f"*52 + ".gguf")
    conflict.touch()
    with pytest.raises(ValueError, match="ambiguous"):
        local.resolve_id(cache, digest[:12])
    with pytest.raises(ValueError, match="incomplete"):
        local.inspect_cache("verify")
    conflict.unlink()
    model.write_bytes(b"changed")
    with pytest.raises(ValueError, match="integrity"):
        local.inspect_cache("show", digest)


def test_bundle_failure_not_published(tmp_path):
    dest = tmp_path / "dest"

    def fail(_):
        raise OSError("no space")

    with pytest.raises(OSError, match="no space"):
        pack.pack(ROOT / "examples/base", dest, "test", "Apache-2.0", fail)
    assert not dest.exists()
