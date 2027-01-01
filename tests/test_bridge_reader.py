# SPDX-License-Identifier: Apache-2.0
import io
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bench_8gpu as gpu
import bridge_tasks as tasks


def test_bridge_mix_and_identity():
    info = json.loads((ROOT / "data/bridge-reader/inputs.json").read_text())
    targets = {k: sum(v["tokens"].values()) for k, v in info["sections"].items()}
    assert info["run"]["sha256"] == gpu.PUBLIC_RANKS[gpu.BRIDGE]
    assert info["base"] == gpu.PUBLIC_RANKS[gpu.BALANCED]
    assert gpu.public_root(gpu.BALANCED) != gpu.public_root(gpu.BRIDGE)
    assert sum(info["education"].values()) == 400_000_000
    assert targets["direct"] + info["existing_reading"] == targets["join"] == 200_000_000
    assert targets["search"] == 150_000_000
    assert targets["missing"] + info["existing_missing"] == 50_000_000
    assert info["run"]["targets"] == gpu.trial_budget(gpu.BRIDGE) == 10**9


def test_supporting_edges_and_missing_links():
    rng = random.Random(102)
    for relation in tasks.RELATIONS:
        for missing in (False, True):
            for _ in range(100):
                q, first, second, anchor, bridge, answer = tasks.scene(
                    rng, relation, 3, missing=missing
                )
                assert anchor in q
                assert any(anchor in line and bridge in line for line in first)
                assert len(first) == len(second) == 3
                if missing:
                    assert answer == "Not stated."
                    assert not any(bridge in line for line in second)
                else:
                    assert any(bridge in line and answer in line for line in second)
                assert "bag " not in q


def test_search_only_sees_prior_evidence():
    q = "Where was the designer of Solar born?"
    a, b = "Iris designed Solar.", "Iris was born in Lima."
    rows = list(tasks.episodes(q, a, b, "Solar", "Iris", "Lima"))
    assert rows[0] == ("Question: " + q + "\nSearch:", "Solar")
    assert rows[1] == (a + "\nQuestion: " + q + "\nSearch:", "Iris")
    assert rows[2] == (a + "\n" + b + "\nQuestion: " + q + "\nAnswer:", "Lima")


def test_framed_tail_swap_never_truncates():
    np = pytest.importorskip("numpy")
    pytest.importorskip("sentencepiece")
    from bridge_reader import framed

    out = io.BytesIO()
    records = [("test", np.arange(n, dtype="<u2")) for n in (20, 15, 25)]
    assert framed(records, 40, out)["tokens"] == {"test": 40}
    got = np.frombuffer(out.getvalue(), dtype="<u2")
    assert got[0] == 25 and got[26] == 15 and len(got) == 42
    with pytest.raises(ValueError, match="insufficient"):
        framed(records, 65, io.BytesIO())
