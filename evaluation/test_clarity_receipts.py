# SPDX-License-Identifier: Apache-2.0
"""Regrade the public Clarity and Density item records without model files."""

import json
import math
from pathlib import Path

import clarity_holdout
import pytest
import score_focus_pairs as pairs
import unseen_rules

from mindseed import pack

DATA = Path(__file__).resolve().parents[1] / "data"


def read(path):
    return json.loads((DATA / path).read_bytes())


@pytest.mark.parametrize("trial", ("clarity", "density"))
def test_bank_screen(monkeypatch, tmp_path, trial):
    bank = read(f"{trial}1b/holdout.json")
    if trial == "density":
        assert not bank["overlap"]["format-density1b"]
    assert bank["heldout_sha256"] == clarity_holdout.PIN
    omitted = set().union(*bank["overlap"].values())
    assert sorted(omitted) == bank["excluded"]
    assert len(omitted) == 3
    for m in read(f"{trial}1b/fresh.json")["models"]:
        name = m["recipe"]
        result = bank["models"][name]
        assert result["sha256"] == m["sha256"]
        assert len(result["losses"]) == 21
        assert omitted.isdisjoint(result["losses"])
        for field, mean in result["means"].items():
            values = [v for k, v in result["losses"].items() if k.startswith(field + "/")]
            assert math.isclose(mean, sum(values) / len(values))
    monkeypatch.setattr(clarity_holdout, "screen", lambda _: ({}, bank["overlap"]))
    with pytest.raises(ValueError, match="loss-bank"):
        clarity_holdout.preflight(tmp_path, "format-clarity1b")


@pytest.mark.parametrize(
    ("trial", "controls_file", "fresh", "retest"),
    [
        ("clarity", "reason1b/transfer.json", 162943827501, 851973062741),
        ("density", "clarity1b/fresh.json", 71245017899, 162943827501),
    ],
)
def test_two_premise_exams(trial, controls_file, fresh, retest):
    old = read(controls_file)
    controls = {m["recipe"]: m for m in old["models"]}
    pins = {k: m["sha256"] for k, m in controls.items()}
    pins[f"format-{trial}1b"] = read(f"{trial}1b/results.json")["training"]["sha256"]
    for key, seed in (("fresh", fresh), ("retest", retest)):
        receipt = read(f"{trial}1b/{key}.json")
        rows = pairs.exam(seed)
        digest = pack.digest(pack.canonical(rows))
        assert len(receipt["models"]) == len(pins)
        assert {m["recipe"] for m in receipt["models"]} == pins.keys()
        assert {m["recipe"] for m in receipt["overlap"]} == pins.keys()
        for overlap in receipt["overlap"]:
            assert overlap["seed"] == seed
            assert overlap["targets"] == 10**9
            assert not overlap["matching_prompts"]
        for m in receipt["models"]:
            name = m["recipe"]
            assert (m["sha256"], m["seed"], m["exam_sha256"]) == (pins[name], seed, digest)
            digits = m["predictions"]
            assert len(digits) == 800 and set(digits) <= set("0123")
            if key == "retest" and name in controls:
                assert digits == controls[name]["predictions"]
            guesses = list(zip(map(int, digits[::2]), map(int, digits[1::2]), strict=True))
            report = unseen_rules.compare(rows, {name: guesses})
            assert report["models"][name] == receipt["report"]["models"][name]
            margins = m["assignment_margins"]
            assert len(margins) == 400 and all(map(math.isfinite, margins))
            assert sum(v > 0 for v in margins) == m["positive"]
            for row, (a, b), v in zip(rows, guesses, margins, strict=True):
                if (a, b) == (row["i"], row["j"]):
                    assert v >= 0
                if (a, b) == (row["j"], row["i"]):
                    assert v <= 0


@pytest.mark.parametrize(("name", "parent"), [("clarity", "reason"), ("density", "clarity")])
def test_same_measured_checkpoint_and_protocol(name, parent):
    result = read(f"{name}1b/results.json")
    public = result["public_evaluation"]
    training = result["training"]
    manifest = read(f"{name}1b/inputs.json")
    audit = read(f"{name}1b/audit.json")
    assert audit["targets"] == training["targets"] == 10**9
    assert audit["after"]["repeat_occurrences"] == 0
    assert audit["slots"] == manifest["slots"]
    assert audit["exchange_sha256"] == manifest["exchange_sha256"]
    assert training["sha256"] == public["checkpoint"] == result["reading_diagnostics"]["sha256"]
    assert training["recipe"] == manifest["run"]["name"]
    assert not public["disagreements"]
    assert len(public["tasks"]) == 14 and len(public["comparison"]) == 7
    prior = read(f"{parent}1b/results.json")["public_evaluation"]
    for key, task in public["tasks"].items():
        assert task["n"] == len(task["order"]) == prior["tasks"][key]["n"]
        assert task["correct"] == task["order"].count("1")
        for i, grade in public["cpu_checks"][key].items():
            assert int(task["order"][int(i)]) == grade
        if key in public["comparison"]:
            assert public["comparison"][key][name]["correct"] == task["correct"]
            assert public["comparison"][key][parent]["correct"] == prior["tasks"][key]["correct"]
