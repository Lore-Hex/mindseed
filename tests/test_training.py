# SPDX-License-Identifier: Apache-2.0
"""Opt into actual CPU training with MINDSEED_LLAMA_DIR set. No prebuilt model."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from mindseed import pack

ROOT = Path(__file__).resolve().parents[1]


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
    m = pack.pack(ROOT / "examples/base", base, "mindseed-harbor-v1", "Apache-2.0")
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
