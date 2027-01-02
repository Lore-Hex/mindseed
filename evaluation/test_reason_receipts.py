# SPDX-License-Identifier: Apache-2.0
"""Regrade the published predictions without the training corpora or model weights."""

import json
from collections import Counter
from pathlib import Path

import score_focus_pairs as pairs
import score_reason_format as practice
import score_unseen
import unseen_rules

from mindseed import pack

DATA = Path(__file__).resolve().parents[1] / "data" / "reason1b"


def read(name):
    return json.loads((DATA / f"{name}.json").read_bytes())


def test_paired_receipts():
    original = json.loads((DATA.parent / "focus1b/pairs.json").read_bytes())["models"]
    controls = {m["recipe"]: m for m in original}
    expected = {key: m["sha256"] for key, m in controls.items()}
    expected["format-reason1b"] = read("results")["training"]["sha256"]
    for trial in ("transfer", "repeat", "labeled"):
        receipt = read(trial)
        seed = pairs.SEED if trial == "repeat" else 851973062741
        rows = (pairs.labeled_exam if trial == "labeled" else pairs.exam)(seed)
        digest = pack.digest(pack.canonical(rows))
        keys = {"format-reason1b", "format-focus1b"} if trial == "labeled" else set(expected)
        assert {r["recipe"] for r in receipt["overlap"]} == keys
        assert all(not r["matching_prompts"] for r in receipt["overlap"])
        assert {m["recipe"] for m in receipt["models"]} == keys
        for model in receipt["models"]:
            key = model["recipe"]
            assert model["exam_sha256"] == digest and model["seed"] == seed
            assert model["sha256"] == expected[key]
            digits = model["predictions"]
            assert len(digits) == 2 * len(rows)
            guesses = list(zip(map(int, digits[::2]), map(int, digits[1::2]), strict=True))
            scores = unseen_rules.compare(rows, {key: guesses})
            assert scores["models"][key] == receipt["report"]["models"][key]
            if trial == "repeat" and key in controls:
                assert digits == controls[key]["predictions"]


def test_direction_is_invariant_to_answer_priors():
    import numpy as np

    rows = [{"i": 0, "j": 2}, {"i": 2, "j": 0}]
    scores = np.array([[6, 0, 2, 0], [5, 0, 3, 0]] * 2)
    for shift in (0, np.array([0, 6, 99, 1])):
        assert score_unseen.assignment_margins(rows, scores + shift) == [2, -2]

    diagnostic = read("signal")
    for model in read("transfer")["models"]:
        assert diagnostic["exam_sha256"] == model["exam_sha256"]
        result = diagnostic["models"][model["recipe"]]
        assert result["sha256"] == model["sha256"]
        margins = result["assignment_margins"]
        assert len(margins) == 400
        assert result["positive"] == sum(x > 0 for x in margins)
        assert result["negative"] == sum(x < 0 for x in margins)
        assert result["ties"] == margins.count(0)


def test_practice_receipts():
    exam = list(practice.items())
    assert len(exam) == 800
    checksums = {m["recipe"]: m["sha256"] for m in read("labeled")["models"]}
    for mode, receipt in read("format").items():
        assert receipt["content_only"] == (mode == "prefix")
        assert receipt["exam"] == pack.digest(pack.canonical(exam))
        assert receipt["models"].keys() == checksums.keys()
        for key, model in receipt["models"].items():
            assert model["sha256"] == checksums[key]
            bits = model["order"]
            assert len(bits) == 1600 and set(bits) <= {"0", "1"}
            correct, both = Counter(), Counter()
            for (family, _), a, b in zip(exam, bits[::2], bits[1::2], strict=True):
                correct[family] += int(a) + int(b)
                both[family] += int(a == b == "1")
            assert dict(correct) == model["correct"]
            assert dict(both) == model["both"]


def test_public_scores():
    result = read("results")
    public = result["public_evaluation"]
    assert (
        result["training"]["sha256"]
        == result["reading_diagnostics"]["sha256"]
        == public["checkpoint"]
    )
    assert result["training"]["targets"] == read("audit")["targets"] == 10**9
    assert len(public["tasks"]) == 14
    assert not public["disagreements"]
    for name, task in public["tasks"].items():
        assert len(task["order"]) == task["n"]
        assert task["order"].count("1") == task["correct"]
        for index, bit in public["cpu_checks"][name].items():
            assert int(task["order"][int(index)]) == bit
