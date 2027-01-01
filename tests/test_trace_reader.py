# SPDX-License-Identifier: Apache-2.0
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bench_8gpu as gpu
import score_trace
import trace_tasks as tasks


@pytest.fixture
def example():
    return {
        "type": "bridge",
        "question": "Where is the company that owns Summit Works based?",
        "answer": "Durham",
        "supporting_facts": {"title": ["Summit Works", "Elm Group"], "sent_id": [0, 0]},
        "context": {
            "title": ["Summit Works", "Elm Group", "Hill Records"],
            "sentences": [
                ["Summit Works is owned by Elm Group.", "It has 25 workers."],
                ["The company is based in Durham."],
                ["The company is based in Tampa.", "It sells records."],
            ],
        },
    }


def test_search_does_not_see_answer(example):
    item = tasks.chain(example)
    (search, link), (synthesis, answer) = item.follow(random.Random(44)).tasks("positive")
    assert search.endswith("Search:") and link == "Elm Group" and link in search
    assert answer == "Durham" and answer not in search
    assert synthesis.endswith("Answer:") and answer in synthesis
    assert item.first in synthesis and item.last in synthesis


@pytest.mark.parametrize("link", [True, False])
def test_removed_fact_is_the_only_difference(example, link):
    item = tasks.chain(example)
    pair = item.view(random.Random(7), break_link=link)
    (positive, selected), (negative, refused) = pair.tasks("evidence")
    assert refused == "0" and pair.question == pair.missing_question
    assert pair.positive[int(selected) - 1] == item.last
    assert item.answer in positive and (item.answer in negative) == link
    assert (item.first in negative) != link
    assert sum(a != b for a, b in zip(pair.positive, pair.negative, strict=True)) == 1


def test_unannotated_answer_or_leak_is_rejected(example):
    example["supporting_facts"]["sent_id"][1] = 1
    assert tasks.chain(example) is None
    example["supporting_facts"]["sent_id"][1] = 0
    example["context"]["sentences"][0][0] += " Its owner is in Durham."
    assert tasks.chain(example) is None


def test_swaps_require_updating_the_answer():
    rows = tasks.manuals(random.Random(42), verify=False)
    for _ in range(32):
        (first, a), (second, b) = next(rows).tasks("positive")
        assert first != second and a != b
        assert first.split("Question:")[-1] == second.split("Question:")[-1]
        assert a in first and a in second and b in first and b in second


def test_trace_matches_public_recipe_and_holds_token_budget():
    data = ROOT / "data"
    old = json.loads((data / "evidence-reader/inputs.json").read_bytes())
    new = json.loads((data / "trace-reader/inputs.json").read_bytes())
    for key in ("background", "base", "base_lessons", "bridge"):
        assert old[key] == new[key]
    added = {"chain", "follow", "human", "sibling", "swapped"}
    sections = new["sections"]
    assert {k: v for k, v in sections.items() if k not in added} == {
        k: v for k, v in old["sections"].items() if k not in ("evidence", "extract")
    }
    assert sum(sum(sections[k]["tokens"].values()) for k in added) == 16_000_000
    assert all(n > 0 and n % 2 == 0 for k in added for n in sections[k]["examples"].values())
    targets = sum(new["background"].values()) + new["base_lessons"]
    targets += sum(sum(s["tokens"].values()) for s in sections.values())
    assert targets == new["run"]["targets"] == gpu.BUDGET
    assert new["run"]["name"] == gpu.TRACE and gpu.TRACE in gpu.BOOT_RECIPES
    assert new["run"]["sha256"] == gpu.RANK_PINS[gpu.public_root(gpu.TRACE)]


def test_prior_results_use_same_pinned_questions():
    data = ROOT / "data"
    baselines = json.loads((data / "trace-reader/baselines.json").read_bytes())
    for name in ("contrast", "evidence"):
        old = json.loads((data / f"{name}-reader/results.json").read_bytes())
        assert old["training"]["sha256"] == baselines[name]["sha256"]
        scores = baselines[name]["scores"]
        assert scores["sample_sha256"] == score_trace.PIN
        for group in ("link", "end"):
            assert scores[group]["n"] == 128
            assert scores[group]["keywords"] == baselines["contrast"]["scores"][group]["keywords"]
