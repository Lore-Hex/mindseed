# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from types import SimpleNamespace

import pytest

from mindseed import cli, dataset, local, lookup, pack

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def reader(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import build_reader

    return build_reader


def test_editions_are_independent_and_reproducible(reader, tmp_path):
    first, other, copy = (tmp_path / n for n in ("first", "other", "copy"))
    a = reader.build(first)
    b = reader.build(other, 1)
    assert reader.build(copy) == a
    assert reader.archive(first, tmp_path / "a.zip") == reader.archive(copy, tmp_path / "b.zip")
    assert a["root"] == b["root"]
    assert a["reference_root"] != b["reference_root"]
    assert a["source_checksums_sha256"] != b["source_checksums_sha256"]
    assert dataset.inputs([first], []) == dataset.inputs([other], [])
    plans = [cli.execute(cli.parser().parse_args(["plan", str(p)])) for p in (first, other)]
    assert plans[0] == plans[1]
    for edition, (drive, pins) in enumerate(((first, a), (other, b))):
        library = drive / "references"
        m = pack.load(library / "manifest.json", pins["reference_root"])
        for i, name in enumerate(reader.STATIONS):
            color = reader.COLORS[(i + edition) % len(reader.COLORS)]
            expected = reader.station(name, color)
            assert expected not in "".join(reader.lessons())
            result = lookup.lookup(library, m, f"What is the signal at {name}?",
                                   filename="stations.txt")
            hit, = result["base"]
            assert hit["text"] == expected
            assert reader.register(edition).encode()[hit["start"]:hit["end"]] == expected.encode()
        with pytest.raises(ValueError, match="file not in manifest"):
            lookup.lookup(library, m, "signal", filename="../signals.txt")
    with pytest.raises(ValueError):
        cli.verify_usb(other, a["root"], a["source_checksums_sha256"])
    chunk = next((first / "references/chunks").iterdir())
    chunk.write_bytes(b"wrong")
    with pytest.raises(ValueError):
        cli.verify_usb(first, a["root"], a["source_checksums_sha256"])
    pack.verify(first, pack.load(first / "manifest.json", a["root"]))


def test_no_implicit_reference_training(tmp_path):
    def run(*opts):
        return cli.execute(cli.parser().parse_args([
            "pack", str(ROOT / "examples"), str(tmp_path / "drive"), "--source", "demo",
            "--license", "demo", "--usb", "--references", str(ROOT / "examples/base"), *opts]))

    with pytest.raises(ValueError, match="together"):
        run()
    with pytest.raises(ValueError, match="separate"):
        run("--reference-source", "test", "--reference-license", "test")


def test_reopen_exact_citation(tmp_path, reader, capsysbinary):
    pins = reader.build(tmp_path / "drive")
    lib = tmp_path / "drive/references"
    root = pins["reference_root"]
    query = ["lookup", str(lib), "--expect-root", root, "--file", "stations.txt",
             "--query", "signal at Birch"]
    hit, = cli.execute(cli.parser().parse_args(query))["base"]
    args = ["read", str(lib), hit["file"], "--span", str(hit["start"]), str(hit["end"])]
    assert cli.main(args) == 1
    assert cli.main([*args, "--expect-root", root]) == 0
    assert capsysbinary.readouterr().out == hit["text"].encode()
    assert cli.main([*args, "--expect-root", "f"*64]) == 1
    assert not capsysbinary.readouterr().out


@pytest.mark.skipif(not Path("/dev/stdin").exists(), reason="requires a pipe")
def test_draft_needs_evidence_and_cannot_manufacture_citation(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    plan = {"profile": "ms-50m", "quant": "Q8_0"}
    build = local.key(plan)
    model = local.cache_dir() / (build + ".gguf")
    model.write_bytes(b"demo")
    model.with_suffix(".json").write_bytes(pack.canonical({"plan": plan, "sha256": local.file_hash(model)}))
    monkeypatch.setattr(local, "runtime", lambda *_: "llama-completion")
    calls = []

    def complete(cmd, **kw):
        assert "--offline" in cmd and "secret" not in str(cmd)
        assert b"secret" in kw["input"] and b"green" in kw["input"]
        calls.append(cmd)
        return SimpleNamespace(stdout=b"green.\nfile: fake" if len(calls) == 1 else b"red.")

    monkeypatch.setattr(lookup.subprocess, "run", complete)
    row = {"file": "colors.txt", "start": 10, "text": "Caf\u00e9 signal: green."}
    result = {"base": [row]}
    hit = lookup.draft(result, "secret", build, tmp_path)
    assert hit["text"] == "green."
    assert hit["citation"] == {"file": "colors.txt", "start": 24, "end": 30,
                               "collection": "base", "index": 0}
    missed = lookup.draft(result, "secret", build, tmp_path)
    assert missed["status"] == "not_in_sources" and "text" not in missed
    assert lookup.draft({}, "secret", build, tmp_path)["status"] == "no_matches"
    row["text"] = "x" * 1024
    assert lookup.draft(result, "secret", build, tmp_path)["status"] == "context_too_small"
    assert len(calls) == 2


def test_fused_optimizer_is_explicit_and_part_of_build_id(reader, tmp_path):
    reader.build(tmp_path / "drive")
    args = ["plan", str(tmp_path / "drive"), "--profile", "ms-50m", "--steps", "16"]
    with pytest.raises(ValueError, match="mps"):
        cli.execute(cli.parser().parse_args([*args, "--fused-adamw"]))
    args += ["--device", "mps"]
    default = cli.execute(cli.parser().parse_args(args))
    fused = cli.execute(cli.parser().parse_args([*args, "--fused-adamw"]))
    assert default["build_id"] != fused["build_id"] and fused["plan"]["fused_adamw"]
    assert "fused_adamw" not in default["plan"]


def test_education_drive_contains_readable_gpu_sources_only(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import education_drive as education

    education.copy_sources(tmp_path)
    assert {p.name for p in (tmp_path / "kernels").iterdir()} == {
        "Dockerfile", "compile.py", "loss.cu", "qk.cu"}
    assert (tmp_path / "scripts/fused_qk.py").is_file()
    for path in tmp_path.rglob("*"):
        if path.is_file():
            path.read_text(encoding="utf-8")
            assert path.suffix not in {".gguf", ".cubin", ".ptx", ".bin"}


def test_offline_drive_integrity_and_hosted_exclusion(tmp_path, monkeypatch):
    drive = tmp_path / "drive"
    store = drive / "training"
    (store / "manifests").mkdir(parents=True)
    doc = store / "evaluation.json"
    doc.write_bytes(b"[]")
    for folder in (drive, store):
        with pytest.raises(ValueError, match="offline Education"):
            dataset.inputs([folder], [])
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import education_drive as education

    sums = education.checksums(drive, [doc])
    pin = pack.digest(sums)
    (drive / "SHA256SUMS").write_bytes(sums)
    assert education.verify(drive, pin)["verified"]
    extra = drive / "extra.txt"
    extra.write_bytes(b"additional text")
    with pytest.raises(ValueError, match="differ"):
        education.verify(drive, pin)
    extra.unlink()
    extra.symlink_to(doc)
    with pytest.raises(ValueError, match="link"):
        education.verify(drive, pin)
    (drive / "SHA256SUMS").write_bytes(b"replacement")
    with pytest.raises(ValueError, match="pin"):
        education.verify(drive, pin)
