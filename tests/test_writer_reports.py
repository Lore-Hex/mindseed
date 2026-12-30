# SPDX-License-Identifier: Apache-2.0
"""Check the recorded experiment pairs even in CI without the ML extras."""

import json
from pathlib import Path

import pytest


def read(name):
    root = Path(__file__).resolve().parents[1] / "data/wsp100/writer"
    return json.loads((root / (name + ".json")).read_text())


@pytest.mark.parametrize("subject", ["smol360", "qwen3"])
@pytest.mark.parametrize("task", ["facts", "route", "compare"])
def test_writer_comparison(subject, task):
    run = read(f"{subject}-{task}")
    assert run["subject"] == subject and run["task"] == task
    assert run["wiki_paragraphs"] == 200
    assert run["requests"] <= 50 and run["ridge_edit"]["passes"] <= 50
    assert set(run["methods"]) == {"base", "writer", "fixed", "ridge"}
    for result in run["methods"].values():
        bits = result["bits"]
        assert len(bits) == result["n"] == (24 if task == "facts" else 128)
        assert sum(bits) == result["exact"]
        assert len(result["controls"]) == 12
        assert sum(result["controls"]) == result["correct_controls"]
        if task == "facts":
            assert sum(bits[:12]) == result["direct"]
            assert sum(bits[12:]) == result["rewrites"]
        else:
            for key in ("", "choice_"):
                seq = result[key + "bits"]
                assert result[key + "both"] == sum(
                    x and y for x, y in zip(seq[::2], seq[1::2], strict=True)
                )


@pytest.mark.parametrize("suffix", ["", "-family"])
def test_same_problem_set_for_both_writers(suffix):
    ms, mlp = (read(s + suffix) for s in ("induction", "mlp"))
    for k in ("seed", "steps", "split", "train", "test"):
        assert ms[k] == mlp[k]
    for report in (ms, mlp):
        assert report["train"] + report["test"] == 57597
        assert report.get("family", False) == bool(suffix)
        assert report["test"] == len(report["unseen_bits"])
        assert report["unseen"] == report["unseen_bits"].count("1")
        assert set(report["unseen_bits"]) <= {"0", "1"}
        assert set(report["named"]) == {
            "add",
            "subtract",
            "reverse_subtract",
            "xor",
            "and",
            "or",
            "copy",
        }
