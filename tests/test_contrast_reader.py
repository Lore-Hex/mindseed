# SPDX-License-Identifier: Apache-2.0
import hashlib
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
import score_titles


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


def test_competing_score_requires_both_questions_in_both_orders(monkeypatch):
    rows = [
        (
            uid,
            f"Question: Who leads {org}?\nSearch:",
            f"{leader} leads {org}.\nQuestion: Who leads {org}?\nSearch:",
            "",
            org,
            leader,
            "",
        )
        for uid, org, leader in (("a", "Oak Inc", "Amy"), ("b", "Pine Ltd", "Bob"))
    ]
    monkeypatch.setattr(score_titles, "cases", lambda *_: rows)
    for key in ("IDS", "PAIR_IDS"):
        monkeypatch.setattr(score_titles, key, hashlib.sha256(b"a\nb").hexdigest())
    monkeypatch.setattr(score_titles, "COUNT", 2)

    class Tokens:
        def encode(self, prompt, **kwargs):
            return prompt.split()

    def copy_first(prompts):
        return [p.split()[0] for p in prompts]

    result = score_titles.compete(None, Tokens(), copy_first, None)
    assert result["title"]["correct"] == 2
    assert result["all_four"]["correct"] == 0
    perfect = score_titles.compete(None, Tokens(), lambda _: ["Amy", "Bob"] * 2, None)
    assert perfect["all_four"]["correct"] == 1
    monkeypatch.setattr(score_titles, "PAIR_IDS", "bad")
    with pytest.raises(ValueError, match="changed competing"):
        score_titles.compete(None, Tokens(), copy_first, None)


def test_extra_questions_cannot_be_scored_as_the_original_set(monkeypatch):
    monkeypatch.setattr(score_titles, "EXTRA_IDS", hashlib.sha256(b"extra").hexdigest())
    assert score_titles.identity(["extra"], True)["ids_sha256"] == score_titles.EXTRA_IDS
    with pytest.raises(ValueError, match="changed evaluation sample"):
        score_titles.identity(["extra"])


def test_published_models_and_holdouts_match():
    report = json.loads((ROOT / "data/contrast-reader/results.json").read_bytes())
    prior = json.loads((ROOT / "data/relay-reader/results.json").read_bytes())
    previous = {
        **report["relay"],
        "lookup": prior["lookups"]["relay"],
        "reading": prior["reading"]["relay"],
        "titles": prior["titles"]["relay"],
        "probes": prior["controlled"]["relay"],
    }
    for dataset, result in report["contrast"].items():
        assert result["sha256"] == report["training"]["sha256"]
        assert previous[dataset]["sha256"] == report["relay"]["sha256"]
    for model in (previous, report["contrast"]):
        for dataset in ("lookup", "extra", "paired"):
            s = model[dataset]["scores"]
            assert s["split_sha256"] == score_titles.PIN
            expected = score_titles.EXTRA_IDS if dataset == "extra" else score_titles.IDS
            assert s["ids_sha256"] == expected
        paired = model["paired"]["scores"]
        assert paired["pairs_sha256"] == score_titles.PAIR_IDS
        bits = paired["title"]["order"]
        assert len(bits) == score_titles.COUNT * 2
        assert paired["all_four"]["correct"] == sum(
            bits[i : i + 4] == "1111" for i in range(0, len(bits), 4)
        )
    transitions = report["reading_transitions_relay_to_contrast"]
    assert sum(transitions.values()) == 800
    for position, model in enumerate((previous, report["contrast"])):
        right = sum(n for k, n in transitions.items() if k.split(":")[position] == "right")
        assert right == model["reading"]["reading"]["exact_answers"]
