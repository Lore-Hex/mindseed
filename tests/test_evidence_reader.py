# SPDX-License-Identifier: Apache-2.0
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bench_8gpu as gpu
import evidence_lookup as lookup
import evidence_tasks as tasks
import score_evidence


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


def test_quote_requires_agreement_and_exact_unique_span():
    assert tasks.stable_choice(["2", "1", "3"]) == 1
    for replies in (["1", "1", "1"], ["0", "0", "0"], ["2", "1", "3."]):
        assert tasks.stable_choice(replies) is None
    lines = ["Two old rooms.", "One new room.", "A room in Oslo."]
    assert tasks.literal(lines, "room") is None
    assert tasks.literal(lines, "roo") is None
    assert tasks.literal(lines, "Oslo") == 2
    assert tasks.literal(lines, "Not stated.") is None


def test_local_quote_preserves_utf8_offsets_and_never_prints_a_guess():
    text = "The caf\u00e9 opens daily. The hall opens at noon. Tickets are free."
    hits = [{"text": text, "file": "hours.txt", "start": 9}]
    question = "When does it open?"

    def run(last):
        answers = iter(["2", "1", "3", last])
        return lookup.find(hits, question, lambda _: next(answers))

    out = run("noon")
    start, end = out["citation"]["start"], out["citation"]["end"]
    assert text.encode()[start - 9 : end - 9].decode() == out["quote"] == "The hall opens at noon."
    assert run("daily") == {"status": "no_confident_quote"}
    assert run("midnight") == {"status": "no_confident_quote"}
    assert lookup.find([], question, None) == {"status": "insufficient_candidates"}


def test_invalid_choices_are_not_explicit_refusals():
    pair = next(score_evidence.specs())
    result = score_evidence.score([pair], lambda prompts: ["invalid"] * len(prompts))
    assert result["invalid_choices"] == 2
    assert result["explicit_zero_missing"] == result["refusals"] == 0
    assert result["confirmed"]["both"] == 0
    assert result["stable"]["supported"] == 0
