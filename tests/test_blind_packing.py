# SPDX-License-Identifier: Apache-2.0
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bench_8gpu as gpu


def test_blind_schedule():
    receipt = json.loads((ROOT / "data/blind1b/inputs.json").read_bytes())
    run = receipt["run"]
    assert gpu.BLIND in gpu.BOOT_RECIPES
    assert run["name"] == gpu.BLIND
    assert gpu.RANK_PINS[gpu.public_root(gpu.BLIND)] == run["sha256"]
    assert gpu.trial_budget(gpu.BLIND) == run["targets"] == 10**9
    assert gpu.trial_shape(gpu.BLIND) == gpu.trial_shape(gpu.BOUNDARY)
    assert gpu.ANSWER_WEIGHT[gpu.BLIND] == 1 and run["marked"] == 0
    assert run["distinct_windows"] == 976563
    assert [sorted(p["targets"].items()) for p in receipt["phases"]] == [
        sorted(
            {
                "execute": a * 10**6,
                "evidence": b * 10**6,
                "systems": c * 10**6,
                "revision": d * 10**6,
                "prose": e * 10**6,
            }.items()
        )
        for a, b, c, d, e in [(100, 60, 40, 20, 180), (100, 90, 90, 30, 90), (40, 50, 60, 20, 30)]
    ]


def test_exact_tail():
    pytest.importorskip("sentencepiece")
    from assemble_blind import exact_tail

    assert exact_tail([53, 59, 61], 114) == [0, 2]
    with pytest.raises(ValueError, match="no exact"):
        exact_tail([53, 59, 61], 106)


def test_pair_separation():
    pytest.importorskip("sentencepiece")
    from assemble_blind import pack_side

    sizes = [211, 412, 412, 188, 253, 103, 209, 157, 322, 500, 436]
    data = np.repeat(np.arange(1, len(sizes) + 1), sizes)
    records = [("a", int(i), n) for i, n in zip(np.cumsum([0] + sizes[:-1]), sizes, strict=True)]
    out = np.zeros((24, 1024), dtype="<u2")
    rng = random.Random(2)
    pos = 0
    for _ in range(2):
        start = pos
        pos, tails = pack_side(records, {"a": data}, out, start, rng)
        rows = out[start:pos]
        assert int(np.count_nonzero(rows == 0)) == sum(
            n * len(indices) for n, indices in tails.items()
        )
        for i, n in enumerate(sizes, 1):
            where, cols = np.where(rows == i)
            assert len(set(where)) == 1 and len(cols) == n and cols[-1] - cols[0] + 1 == n
