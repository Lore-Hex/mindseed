# SPDX-License-Identifier: Apache-2.0
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
pytest.importorskip("sentencepiece")
import bench_revision as bench
import induce_machine as im
import program_english as cli
import revise_machine as rev
import spec_writer as spec

from mindseed.train import Decoder


def test_first_witness_and_visible_signals_agree():
    train, held, _ = im.split(True)
    candidate = train[:512]
    target = held[:512]
    x, lens, expected = bench.inspect(candidate, target)
    ax, al, ay = rev.feedback(candidate, im.demonstrations(target))
    assert torch.equal(lens, al) and torch.equal(expected, ay)
    assert torch.equal(
        rev.evidence(candidate, x, lens, expected), rev.evidence(candidate, ax, al, ay)
    )
    assert not bench.passed(candidate, x, lens, expected).any()
    assert bench.passed(target, x, lens, expected).all()
    assert all(
        im.same(c, t) == (length == 0)
        for c, t, length in zip(candidate.tolist(), target.tolist(), lens.tolist(), strict=True)
    )


def test_no_leakage_across_language_styles():
    lines = spec.clauses()
    train = {s for i, s in enumerate(lines) if i // 32 in spec.TRAIN_STYLES}
    train.update(spec.expanded())
    assert not train.intersection(lines[96:160])
    assert len(train.intersection(bench.outside())) == 16
    refs = im.references()
    rng = torch.Generator().manual_seed(4)
    doc = spec.documents(refs, None, rng, True)
    for ids in doc:
        assert {lines[i] for i in ids} <= train
        assert (ids % 32 // 4).sort().values.tolist() == list(range(8))


def test_spec_reader_invariant_to_rule_order():
    core = Decoder((32, 2, 4, 64, 24, 16), 24)
    model = spec.SpecWriter(core, True)
    x = torch.randn(5, 8, 96)
    w = model(x)
    assert w.shape == (5, 98)
    torch.testing.assert_close(w, model(x.flip(1)), atol=1e-5, rtol=1e-5)
    with pytest.raises(ValueError):
        model(x[:, :7])


def test_repair_generates_98_weights_from_local_observations():
    model = rev.LocalReviser(Decoder((32, 2, 4, 64, 24, 16), 24))
    refs = im.references()
    obs = rev.evidence(refs, *bench.inspect(refs, refs.flip(0)))
    weights = model(obs)
    assert weights.shape == (7, 98)
    im.m.transition(weights).mean().backward()
    assert model.writer.core.blk[-1].ffn_down.weight.grad.abs().sum() > 0
    assert model.repair[-1].weight.grad.abs().sum() > 0
    assert model.writer.core.blk[0].ffn_down.weight.grad is None


def test_cli_requires_consistent_and_complete_examples(tmp_path):
    path = ROOT / "data/wsp100/verified-programs/adder.cases"
    assert torch.equal(cli.check_file(path), im.demonstrations(im.references()[:1]))
    assert torch.equal(
        cli.check_file(path.with_name("subtract.cases")), im.demonstrations(im.references()[1:2])
    )
    assert cli.symbols("10", "01") == (1, 2)
    with pytest.raises(ValueError):
        cli.symbols("11", "0")
    f = tmp_path / "cases"
    f.write_text("000 000 000\n")
    with pytest.raises(ValueError, match="coverage"):
        cli.check_file(f)
    f.write_text("000 000 000\n100 100 001\n")
    with pytest.raises(ValueError, match="inconsistent"):
        cli.check_file(f)


def test_verified_drafts_cannot_be_rewritten():
    def fail(*_):
        pytest.fail("already equivalent")

    refs = im.references()
    result = bench.run_loop(fail, refs, refs, "cpu")
    assert result["bits"] == "1" * len(refs)
