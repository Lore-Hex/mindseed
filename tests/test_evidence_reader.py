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
import prepare_reader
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
    monkeypatch.setattr(prepare_reader, "questions", lambda *a, **kw: rows)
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
        return lookup.find(hits, question, lambda _: next(answers), method="evidence")

    out = run("noon")
    start, end = out["citation"]["start"], out["citation"]["end"]
    assert text.encode()[start - 9 : end - 9].decode() == out["quote"] == "The hall opens at noon."
    assert run("daily") == {"status": "no_confident_quote"}
    assert run("midnight") == {"status": "no_confident_quote"}
    assert lookup.find([], question, method="evidence") == {"status": "insufficient_candidates"}


def test_literal_default_keeps_short_identifiers_and_abstains_on_ambiguity():
    hit = {"file": "guide.txt", "start": 9, "text": "The R7S interval is 60 s. The R7 uses kit A."}
    question = "What is the R7 interval?"
    assert lookup.find([hit], question) == {"status": "no_unique_match"}
    hit["text"] += " The R7 interval is 15 s."
    quote = lookup.find([hit], question)
    assert quote["quote"] == "The R7 interval is 15 s."
    assert quote["citation"]["start"] == 9 + hit["text"].index(quote["quote"])
    assert lookup.find([hit], "What is the?") == {"status": "no_unique_match"}
    hit["text"] += " The R7 interval is 20 s."
    assert lookup.find([hit], question) == {"status": "no_unique_match"}


def test_invalid_choices_are_not_explicit_refusals():
    pair = next(score_evidence.specs())
    result = score_evidence.score([pair], lambda prompts: ["invalid"] * len(prompts))
    assert result["invalid_choices"] == 2
    assert result["explicit_zero_missing"] == result["refusals"] == 0
    assert result["confirmed"]["both"] == 0
    assert result["stable"]["supported"] == 0


def test_blanket_refusals_lose_the_supported_half():
    pair = next(score_evidence.specs())
    result = score_evidence.score([pair], lambda prompts: ["Not stated."] * len(prompts))
    assert result["refusals"] == result["false_refusals"] == 1
    assert result["answer_and_refuse"] == 0


def test_matched_evaluation_receipts():
    report = json.loads((ROOT / "data/evidence-reader/results.json").read_bytes())
    prior = json.loads((ROOT / "data/contrast-reader/results.json").read_bytes())
    assert report["training"]["targets"] == gpu.BUDGET
    assert report["comparison"]["sha256"] == prior["training"]["sha256"]
    for result in report["evidence"].values():
        assert result["sha256"] == report["training"]["sha256"]
    assert report["comparison"]["sentences"]["sha256"] == report["comparison"]["sha256"]
    for run in (report["evidence"], report["comparison"]):
        scores = run["sentences"]["scores"]
        assert scores["sample_sha256"] == score_evidence.PIN
        assert scores["guides"]["terms_control"] == score_evidence.terms_control(
            score_evidence.specs()
        )
        for group, n in (("removed", 256), ("human", 256), ("guides", 48)):
            assert scores[group]["n"] == n
            for method in ("keywords", "answer_span", "choice", "stable", "confirmed"):
                result = scores[group][method]
                good, bad = result["support_order"], result["false_order"]
                assert len(good) == len(bad) == n
                assert good.count("1") == result["supported"]
                assert bad.count("1") == result["false_quotes"]
                assert (
                    sum(x == "1" and y == "0" for x, y in zip(good, bad, strict=True))
                    == result["both"]
                )
