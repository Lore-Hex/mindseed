# SPDX-License-Identifier: Apache-2.0
import hashlib
import io
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import anchor_sources
import bench_8gpu as gpu


def test_anchor_public_budget_and_pins():
    inputs = json.loads((ROOT / "data/anchor1b/inputs.json").read_bytes())
    assert inputs["sources"] == hashlib.sha256(anchor_sources.MANIFEST.read_bytes()).hexdigest()
    assert len({x["sha256"] for x in anchor_sources.SOURCES.values()}) == 10
    assert inputs["previous"] == gpu.PUBLIC_RANKS[gpu.DISTILL500]
    assert gpu.ANCHOR in gpu.BOOT_RECIPES and inputs["run"]["name"] == gpu.ANCHOR
    assert gpu.RANK_PINS[gpu.public_root(gpu.ANCHOR)] == inputs["run"]["sha256"]
    assert inputs["run"]["targets"] == gpu.BUDGET == 10**9
    assert sum(x["targets"] for x in inputs["spans"].values()) == 60_000_000
    assert sum(x["targets"] for x in inputs["wiki"].values()) == 80_000_000
    assert sum(x["targets"] for x in inputs["retained"].values()) == 440_000_000
    assert sum(inputs["background"].values()) == 76_396_688
    assert inputs["run"]["distinct_windows"] == 976563


def test_retain_uses_binary_order_not_sorted_keys(tmp_path, monkeypatch):
    pytest.importorskip("sentencepiece")
    import assemble_anchor as a

    folder = tmp_path / "distill500/build"
    folder.mkdir(parents=True)
    path = folder / "lessons.u16"
    frames = [np.array([1, i, 2], dtype="<u2") for i in range(3, 7)]
    with path.open("wb") as out:
        a.write_group(out, frames)
    monkeypatch.setattr(
        a,
        "PRIOR",
        {
            "lessons_sha256": a.local.file_hash(path),
            "sections": {
                "cards": {"targets": 3, "lessons": 1},
                "faq": {"targets": 6, "lessons": 2},
                "tutorial": {"targets": 3, "lessons": 1},
            },
        },
    )
    monkeypatch.setattr(a, "SPANS", {"demo": 3})
    kept = io.BytesIO()
    a.retained(tmp_path, kept)
    assert [int(r[1]) for r in a.read_frames(np.frombuffer(kept.getvalue(), dtype="<u2"))] == [
        3,
        4,
        6,
    ]


def test_anchor_support_and_unsupported_prompts():
    pytest.importorskip("sentencepiece")
    import anchor_qa as a

    lines = (
        "The coastal river passes through Durham.",
        "The river enters the sea.",
        "The valley is wide.",
        "Rainfall supplies water.",
    )
    q = "Which city does the coastal river pass through?"
    assert a.relevant(q, "Durham", lines, set(a.sources.words(q)))
    assert not a.relevant(q, "Durham", lines, {"river", "coastal"})
    assert not a.relevant(q, "Durham", lines + (lines[0],), set(a.sources.words(q)))
    assert not a.matched(lines[:3], q, "Durham", None, random.Random(2))
    pair = a.matched(lines, q, "Durham", None, random.Random(2))
    (p, label), (n, absence) = pair.tasks("extract")
    assert label in p and label not in n and absence == "Not stated." and q in n
    other = "What is the river depth?"
    human = a.matched(lines, q, "Durham", other, random.Random(2))
    assert human.positive == human.negative and human.missing_question == other


def test_reading_lengths_use_shortest_gold_and_match_prompts():
    import reading_lengths as lengths

    pairs = [("one", {("pink",), ("light", "pink")}, "two", {("a", "b", "c")})]
    row = {
        "order": "1a",
        "prompts_sha256": lengths.pack.digest(lengths.pack.canonical(["one", "two"])),
    }
    result = lengths.breakdown({"trial": row}, pairs)["trial"]
    assert result["1"]["correct"] == result["3+"]["false_abstentions"] == 1
    assert result["2"]["n"] == 0
    with pytest.raises(ValueError, match="wrong questions"):
        lengths.breakdown({"trial": row}, [("other", *pairs[0][1:])])
    with pytest.raises(ValueError):
        lengths.breakdown({"trial": dict(row, order="1")}, pairs)
