# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bench_8gpu as gpu
import fetch_distill500 as fetch


class Holdout:
    def __init__(self, marker):
        self.marker = marker

    def matches(self, text):
        return self.marker in text


PARENT = (
    "Condensation occurs when water vapor cools and becomes liquid droplets. "
    "A coastal valley can hold pockets of warm air above the ground. "
    "Clouds also contain tiny particles of dust and other materials. "
    "Sunlight supplies energy for evaporation from the ocean surface."
)
QUESTION = "What happens when water vapor cools?"
ANSWER = "Water vapor cools and becomes liquid droplets through condensation."


def test_card_has_distinct_original_evidence_and_no_teacher_answer():
    pytest.importorskip("sentencepiece")
    import distill_cards as cards

    match = cards.candidate(PARENT, f"Q: {QUESTION}\nA: {ANSWER}")
    assert match and match[2].startswith("Condensation occurs")
    for position in range(3):
        prompt, label = cards.exercise(match, position)
        assert f"[{label}] {match[2]}" in prompt and int(label) == position + 1
        assert ANSWER not in prompt and QUESTION in prompt
        assert all(line in PARENT for line in match[2:])
    assert (
        cards.candidate(PARENT, f"Q: {QUESTION}\nA: The speed of sound increases dramatically.")
        is None
    )
    assert cards.candidate(PARENT, "Q: What is this document about?\nA: " + ANSWER) is None


def test_rewrite_filters_do_not_invent_quantities_or_include_holdouts():
    pytest.importorskip("sentencepiece")
    import distill500 as distill

    row = {
        "rollout_results": [{"finish_reason": "stop", "text": PARENT}],
        "text": PARENT,
        "language": "en",
        "url": "https://example.org/demo",
        "score": 3.5,
        "id": "example",
        "token_count": 55,
    }
    assert distill.quality(row, "tutorial", Holdout("coastal")) == "held_out"
    clean = Holdout("not seen")
    assert distill.quality(row, "tutorial", clean)[0] == PARENT
    row["rollout_results"][0]["text"] = PARENT + " Measurements require 76 minutes."
    assert distill.quality(row, "tutorial", clean) == "unsourced_quantity"
    row["rollout_results"][0].update(text=PARENT, finish_reason="length")
    assert distill.quality(row, "tutorial", clean) == "format"


def test_subset_never_truncates_to_hit_target():
    pytest.importorskip("sentencepiece")
    import assemble_distill500 as build

    sizes = [1000, 1000, 800, 451, 351, 300]
    kept = list(build.exact(((n, i) for i, n in enumerate(sizes)), 3151))
    assert sum(sizes[i] for i in kept) == 3151 and len(set(kept)) == len(kept)
    with pytest.raises(ValueError, match="not enough"):
        list(build.exact([(15, 1), (15, 2)], 29))


def test_identity_includes_parent_and_unweighted_opening(monkeypatch):
    pytest.importorskip("sentencepiece")
    import assemble_distill500 as build
    import distill500 as distill

    rng = random.Random(19)

    def record():
        row = np.zeros(1, dtype=distill.INDEX)[0]
        for key in ("parent", "opening", "id"):
            row[key] = rng.randbytes(16)
        return row

    ids = np.arange(120, dtype="<u2")
    u = build.Unique([ids])
    assert u.accept(record(), ids + build.MARK) == "repeated_opening"
    first = record()
    assert u.accept(first, ids + 25) is None
    duplicate = record()
    duplicate["parent"] = first["parent"]
    assert u.accept(duplicate, ids + 26) == "same_source"
    monkeypatch.setattr(build, "HOST_LIMIT", 150)
    assert u.accept(record(), ids + 27) == "domain_cap"


def test_pinned_source_hash_and_path(tmp_path):
    entries = fetch.entries()
    assert len(entries) == len({r["path"] for r in entries}) == 60
    old = {
        r["url"].split("/")[-2] + "/" + r["url"].split("/")[-1]
        for name in ("format200_inputs", "reasoning_inputs")
        for r in json.loads((ROOT / f"scripts/{name}.json").read_bytes()).values()
    }
    assert not old.intersection(r["path"] for r in entries)
    p = tmp_path / "bad.parquet"
    p.write_bytes(b"test")
    with pytest.raises(ValueError, match="hash"):
        fetch.checked(p, {"bytes": 4, "sha256": hashlib.sha256(b"nope").hexdigest()})


def test_full_mix_budget():
    previous = json.loads((ROOT / "data/trace-reader/inputs.json").read_bytes())
    spec = json.loads((fetch.MANIFEST.parent / "inputs.json").read_bytes())
    sections = spec["sections"]
    assert sum(s["targets"] for s in sections.values()) == 500_000_000
    shared = previous["base_lessons"] + sum(
        sum(s["tokens"].values()) for s in previous["sections"].values()
    )
    assert shared + sum(spec["retained_background"].values()) == 500_000_000
    assert spec["sources"] == hashlib.sha256(fetch.MANIFEST.read_bytes()).hexdigest()
    assert spec["trace"] == gpu.PUBLIC_RANKS[gpu.TRACE]
    assert spec["run"]["name"] == gpu.DISTILL500
    assert gpu.DISTILL500 in gpu.BOOT_RECIPES
    assert spec["run"]["sha256"] == gpu.RANK_PINS[gpu.public_root(gpu.DISTILL500)]
    assert {k: v["targets"] for k, v in sections.items()} == {
        "tutorial": 245_000_000,
        "faq": 230_000_000,
        "cards": 25_000_000,
    }
    assert spec["run"]["marked"] == previous["run"]["marked"] + sum(
        v["weighted"] for v in sections.values()
    )
    assert spec["source_tokens_reported"] == sum(
        sections[k]["screened"]["source_tokens"] for k in ("faq", "tutorial")
    )
    assert spec["source_tokens_reported"] > sum(v["parent_tokens"] for v in sections.values())
    assert spec["run"]["targets"] == gpu.BUDGET


def test_export_fails_closed_on_changed_lineage(tmp_path, monkeypatch):
    pytest.importorskip("sentencepiece")
    import read_distill500 as export

    spec = json.loads((fetch.MANIFEST.parent / "inputs.json").read_bytes())
    assert export.RECIPE == spec["run"]["name"]
    assert export.NEW == {k: v["targets"] for k, v in spec["sections"].items()}
    item = fetch.entries()[0]
    source = bytes.fromhex(item["sha256"]) + (72).to_bytes(4, "little")
    frames = np.array([3, 1, 42, 2], dtype="<u2").tobytes()
    (tmp_path / "sources.bin").write_bytes(source)
    (tmp_path / "lessons.u16").write_bytes(frames)
    monkeypatch.setattr(export, "NEW", {"demo": 3})
    manifest = {
        "sources": hashlib.sha256(fetch.MANIFEST.read_bytes()).hexdigest(),
        "source_ledger_sha256": hashlib.sha256(source).hexdigest(),
        "lessons_sha256": hashlib.sha256(frames).hexdigest(),
        "sections": {
            "demo": {"lessons": 1, "selection_sha256": hashlib.sha256(source).hexdigest()}
        },
    }
    (result,) = export.annotated(tmp_path, manifest)
    assert result[:3] == ("demo", item["path"], 72)
    manifest["sections"]["demo"]["selection_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="selection"):
        list(export.annotated(tmp_path, manifest))
