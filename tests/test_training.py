# SPDX-License-Identifier: Apache-2.0
"""Opt into actual CPU training with MINDSEED_LLAMA_DIR set. No prebuilt model."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from mindseed import cli, local, pack

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("profile,quant,tokens,option,balanced,no_repack", [
    ("ms-50m", "Q8_0", 64, [], True, True),
    ("ms-50m", "Q8_0", 65, [], True, False),
    ("ms-50m", "Q4_0", 24, [], True, False),
    ("ms-50m", "Q8_0", 24, ["--decode", "greedy"], False, False),
    ("ms-734k", "Q8_0", 24, [], False, False),
    ("ms-124m", "Q8_0", 24, ["--decode", "balanced"], True, False),
])
def test_offline_decoder(tmp_path, monkeypatch, profile, quant, tokens, option, balanced, no_repack):
    from types import SimpleNamespace

    plan = {"profile": profile, "quant": quant}
    model = tmp_path / (local.key(plan) + ".gguf")
    model.write_bytes(b"demo")
    record = {"plan": plan, "sha256": pack.digest(b"demo")}
    model.with_suffix(".json").write_text(json.dumps(record))
    monkeypatch.setattr(local, "cache_dir", lambda: tmp_path)
    monkeypatch.setattr(local, "runtime", lambda folder, exe: folder / exe)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(os, "uname", lambda: SimpleNamespace(machine="arm64"), raising=False)
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda argv, **kw: calls.append((argv, kw)))
    prefix = "An example is"
    args = ["run", model.stem[:12], "--tokens", str(tokens), "--prompt", prefix,
            "--llama-dir", str(tmp_path), *option]
    assert cli.main(args) == 0
    [(cmd, kwargs)] = calls
    assert "--offline" in cmd and cmd[cmd.index("--temp") + 1] == "0"
    assert ("--dry-multiplier" in cmd) == balanced
    assert ("--no-repack" in cmd) == no_repack
    if Path("/dev/stdin").exists():
        assert prefix not in cmd and kwargs["input"] == prefix.encode()
    model.write_bytes(b"changed")
    assert cli.main(args) == 1
    assert len(calls) == 1


@pytest.mark.skipif(not os.environ.get("MINDSEED_LLAMA_DIR"), reason="needs local llama.cpp")
@pytest.mark.parametrize("quant", ["Q4_0", "Q8_0"])
def test_compile_and_run_offline(tmp_path, quant):
    import gguf

    home = tmp_path / "home"
    home.mkdir()
    env = dict(os.environ, HOME=str(home), USERPROFILE=str(home))

    def cli(*args, stdin=None):
        result = subprocess.run(
            [sys.executable, "-I", "-B", ROOT / "mindseed.py", *args],
            env=env, cwd=tmp_path, input=stdin, text=True, capture_output=True, timeout=180,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        return result.stdout

    base, store = tmp_path / "pack", tmp_path / "bases"
    m = pack.pack(ROOT / "examples/base", base, "ms-734k-v1", "Apache-2.0")
    cli("warm", base, "--catalog", ROOT / "catalog.json", "--store", store)
    delta = tmp_path / "personal"
    delta.mkdir()
    note = delta / "notes.md"
    note.write_bytes((ROOT / "examples/delta/notes.md").read_bytes())

    args = [m["root"], "--store", store, "--delta", delta, "--quant", quant]
    plan = json.loads(cli("plan", *args))
    build = json.loads(cli("compile", "--local", *args))
    model = Path(build["path"])
    assert model.parent == home / ".mindseed/cache"
    assert model.stem == plan["build_id"] == build["build_id"]
    assert not build["cache_hit"]
    assert build["metrics"]["initial_loss"] > build["metrics"]["final_loss"]
    assert quant in {t.tensor_type.name for t in gguf.GGUFReader(str(model)).tensors}
    assert json.loads(cli("compile", "--local", *args))["cache_hit"]
    note.unlink()
    store.rename(tmp_path / "disconnected")
    prefix = "The signal word at "
    run = ["run", model.stem, "--tokens", "12"]
    for place, word in (("Indigo Jetty", "tangerine"), ("Copper Cove", "lantern")):
        answer = cli(*run, "--prompt", prefix + place + " is")
        assert answer.strip().startswith(word), answer
    if Path("/dev/stdin").exists():
        assert "tangerine" in cli(*run, stdin=prefix + "Indigo Jetty is\n")
