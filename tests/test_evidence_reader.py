# SPDX-License-Identifier: Apache-2.0
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bench_8gpu as gpu
import evidence_tasks as tasks


def test_annotations_must_have_unique_support():
    lines = tuple(tasks.sentences("Dr. Davis works in Oslo. She moved in 2012. Oslo hired her."))
    assert len(lines) == 3
    assert tasks.match(lines, "When?", ["2012"]) == (1, ("2012",))
    assert tasks.match(lines, "Where?", ["Oslo"]) is None
    assert tasks.match(lines, "In 2012?", ["2012"]) is None
    assert tasks.match(lines, "Where?", ["Oslo", "Norway"]) is None
    assert tasks.match(lines, "Who?", ["Dr. Davis", "She"]) is None


def test_removal_and_human_negatives_are_distinct(monkeypatch):
    context = "[Test] The east gate opens at noon. Staff arrive early. Tickets cost ten. The west gate is closed."
    rows = [
        (context + "\nQuestion: When does the east gate open?\nAnswer:", ["noon"]),
        (context + "\nQuestion: When does the west gate open?\nAnswer:", []),
    ]
    monkeypatch.setattr(tasks, "questions", lambda *a, **kw: rows)
    (group,) = tasks.groups(None, random.Random(42))
    a, b = group
    assert a.positive == b.positive and a.question == a.missing_question
    assert a.positive[a.index].endswith("noon.")
    assert "noon" not in " ".join(a.negative)
    assert sum(x != y for x, y in zip(a.positive, a.negative, strict=True)) == 1
    assert b.question != b.missing_question and b.positive == b.negative
    assert a.tasks("evidence")[0][1] == str(a.index + 1)
    assert a.tasks("evidence")[1][1] == "0"
    assert b.tasks("extract")[1][1] == "Not stated."
    with pytest.raises(ValueError):
        tasks.evidence_prompt(["one"], "why?")


def test_exact_budget_and_reused_inputs():
    a, b = (
        json.loads((ROOT / f"data/{name}-reader/inputs.json").read_bytes())
        for name in ("contrast", "evidence")
    )
    for k in ("base", "background", "base_lessons", "bridge"):
        assert a[k] == b[k]
    for k, v in a["sections"].items():
        if k != "retained":
            assert b["sections"][k] == v
    for k, size in (("extract", 4_000_000), ("evidence", 12_000_000)):
        section = b["sections"][k]
        assert all(n > 0 and n % 2 == 0 for n in section["examples"].values())
        assert sum(section["tokens"].values()) == size
    assert b["run"]["sha256"] == gpu.PUBLIC_RANKS[gpu.EVIDENCE]
    assert b["run"]["targets"] == gpu.BUDGET == 1_000_000_000
    assert b["run"]["marked"] < 4_000_000
