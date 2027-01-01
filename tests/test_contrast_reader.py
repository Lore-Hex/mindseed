# SPDX-License-Identifier: Apache-2.0
import io
import json
import random
import sys
from itertools import islice
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bench_8gpu as gpu


def builder():
    pytest.importorskip("sentencepiece")
    import contrast_reader

    return contrast_reader


def test_pinned_billion_replaces_only_part_of_neon():
    previous, current = (
        json.loads((ROOT / f"data/{name}-reader/inputs.json").read_bytes())
        for name in ("relay", "contrast")
    )
    for key in ("base", "bridge", "background", "base_lessons"):
        assert current[key] == previous[key]
    for name, section in previous["sections"].items():
        if name != "neon":
            assert current["sections"][name] == section
    sections = current["sections"]
    assert sum(sections["contrast"]["tokens"].values()) == 24_000_000
    assert sum(sections["retained"]["tokens"].values()) == 16_000_000
    assert all(n > 0 and n % 2 == 0 for n in sections["contrast"]["examples"].values())
    assert current["run"]["sha256"] == gpu.PUBLIC_RANKS[gpu.CONTRAST]
    assert current["run"]["targets"] == 1_000_000_000
    assert current["run"]["marked"] < 4_000_000


def test_roles_swap_without_changing_questions():
    c = builder()
    groups = list(islice(c.swaps(random.Random(818)), 500))
    assert groups == list(islice(c.swaps(random.Random(818)), 500))
    for (_, text, pair), (_, other, reverse) in zip(groups[::2], groups[1::2], strict=True):
        (q, a), (r, b) = pair
        assert q != r and a != b and text != other
        assert reverse == ((q, b), (r, a))
        for passage in (text, other):
            assert c.span(a, passage) and c.span(b, passage)


def test_distractors_do_not_expose_answers():
    c = builder()
    left = (
        "Lake Hall hires Jon Moss",
        "Who works for Lake Hall?",
        "Jon Moss",
        "Lake Hall",
        "Lisbon",
    )
    right = ("Pine Inn hires Jane Ross", "Who works for Pine Inn?", "Jane Ross", "Pine Inn", "Oslo")
    assert len(list(c.combined([left, right], random.Random(4)))) == 3
    leaked = ("Lisbon: " + right[0], *right[1:])
    assert not list(c.combined([left, leaked], random.Random(4)))


def test_tail_solver_cannot_split_a_pair():
    c = builder()
    block = c.np.array([1, 3, 2], dtype="<u2")
    rows = [("swap", (block, block))] * 5
    with pytest.raises(ValueError, match="intact pairs"):
        c.pack_pairs(rows, 9, io.BytesIO())
    buf = io.BytesIO()
    result = c.pack_pairs(rows, 12, buf)
    assert result == {"examples": {"swap": 4}, "tokens": {"swap": 12}}
    assert len(list(c.relay.read_frames(c.np.frombuffer(buf.getvalue(), dtype="<u2")))) == 4
