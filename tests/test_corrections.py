# SPDX-License-Identifier: Apache-2.0
import itertools
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_8gpu as gpu
import corrections as c
import score_corrections as grade


def test_entities_and_evaluation_families_are_disjoint():
    groups = [
        {r.entity for r in itertools.islice(c.examples(s), 4000)}
        for s in ("train", "dev", "names", "test")
    ]
    groups.append({r.entity for r in grade.tasks("notes", 32)})
    assert all(not (a & b) for a, b in itertools.combinations(groups, 2))
    assert not set(c.TEST[0] + c.TEST[1]) & set(c.CORRECT + c.UNCLEAR + c.DEV[0] + c.DEV[1])


def test_compare_and_swap_and_ambiguous_writes():
    table = {("A", "year"): "1900", ("B", "year"): "1900"}
    for proposal in [
        "skip",
        "A | year | 1901 | 2001",
        "A | year | 1900 | X",
        "A | year | 1900 | 2010 | 2011",
    ]:
        assert not c.apply_proposal(table, proposal)
    assert c.apply_proposal(table, "A | year | 1900 | 1902")
    assert table == {("A", "year"): "1902", ("B", "year"): "1900"}
    note = c.Record("A", "year", "1900", "1902", "?", True, 0)
    edit = c.Record("A", "year", "1900", "1902", "change", False, 0)
    report = grade.score(
        [note, edit, edit], ["A | year | 1900 | 1902", "A | year | 1900 | 1901", "skip"]
    )
    assert report["wrong_writes"] == 2
    assert report["writes_on_unclear"] == report["wrong_on_actionable"] == 1
    assert report["skipped_actionable"] == 1
    assert report["pattern"]["change0"] == {"n": 2, "writes": 1, "exact": 0}
    for split in ("notes", "test", "names"):
        rows = list(grade.tasks(split, 256))
        report = grade.score(rows, [r.answer for r in rows])
        assert report["correct_writes"] == report["actionable"] > 0
        assert report["changed_controls"] == report["wrong_writes"] == 0


def test_wide_public_only():
    cmd = ["cache", "kernels", "--public-mix", gpu.CORRECTIONS]
    wide = cmd + ["--profile", "ms-100m"]
    args = gpu.parse_args(wide)
    assert args.steps == 2 * gpu.STEPS and args.rank_cache and args.fused_qk
    assert gpu.trial_shape(gpu.CORRECTIONS)[2] == 12
    assert gpu.trial_rate(gpu.STEPS, gpu.CORRECTIONS) > gpu.trial_rate(gpu.STEPS - 1, "format")
    for invalid in [
        cmd,
        wide + ["--steps", "30"],
        wide + ["--single"],
        wide + ["--private-return"],
        ["cache", "kernels", "--profile", "ms-100m", "--private-return"],
    ]:
        with pytest.raises(SystemExit):
            gpu.parse_args(invalid)


def test_control_changes_instructions_but_not_facts():
    notes = list(grade.tasks("notes", 32))
    controls = list(grade.tasks("canonical", 32))
    assert len(notes) == len(controls) == 32
    for row, control in zip(notes, controls, strict=True):
        assert row.text != control.text and row.answer == control.answer
        assert control.text.startswith("Do not change" if row.abstain else "Change")


def test_wide_kernel_is_bound_to_width():
    torch = pytest.importorskip("torch")
    from fused_qk import validate

    q = torch.zeros(2, 4, 768, dtype=torch.bfloat16)
    weight = torch.ones(64)
    table = torch.ones(4, 32)
    validate(q, q, weight, weight, table, table, heads=12)
    with pytest.raises(ValueError):
        validate(q, q, weight, weight, table, table)


def test_fact_retrieval_without_unrelated_writes():
    pytest.importorskip("torch")
    from correction_transfer import scoped_lookup
    from edit_retention import retrieval

    facts = [
        ("colour of Copper Hill", "red"),
        ("year of Copper Hill", "1998"),
        ("capital of Cedar Vale", "Alba"),
    ]
    assert retrieval(
        facts,
        ["Which city governs Cedar Vale?", "Colour of Copper Hill?", "Other?"],
        ["a", "b", "c"],
    ) == ["alba", "b", "c"]
    assert scoped_lookup(
        facts, ["Capital of Cedar Vale?", "Language of Cedar Vale?"], ["old", "untouched"]
    ) == ["alba", "untouched"]


def test_refinement_cannot_replace_better_candidate(monkeypatch):
    torch = pytest.importorskip("torch")
    import openwsp_facts as f
    from edit_policy import teacher

    layer = torch.nn.Embedding(4, 3)
    subject = type("Subject", (), {"get_output_embeddings": lambda _: layer})()
    monkeypatch.setattr(f, "features", lambda *_: (torch.zeros(1, 3), None))
    monkeypatch.setattr(f, "replay_states", lambda *_: torch.zeros(1, 3))
    monkeypatch.setattr(f, "projection", lambda w, *_: (w[:1].clone(),))
    errors = iter([5.0, 1.0, 3.0])
    monkeypatch.setattr(f, "deficit", lambda *_: next(errors))

    def update(w, *rest):
        w[0].fill_(rest[-1])

    monkeypatch.setattr(f, "apply_update", update)
    with torch.no_grad():
        _, _, report = f.controlled(
            subject,
            None,
            [("key", "value")],
            lambda rows: list(map(teacher, rows)),
            [([], 0)],
            torch.tensor([0]),
            torch.tensor([0]),
            layer.weight[:1].clone(),
        )
    assert report["accepted"] and torch.all(layer.weight[0] == 4)
