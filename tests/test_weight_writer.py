# SPDX-License-Identifier: Apache-2.0
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
torch = pytest.importorskip("torch")
import bench_writer as bench
import induce_machine as induce
import weight_writer as w
import write_machine as machine

from mindseed.train import Decoder


def episode():
    rng = torch.Generator().manual_seed(314)
    x, y, gaps, guard, query, test = w.structured(rng, 2, 16, 5, "cpu")
    return w.Operands(x, y, gaps, guard, 5), y, query, test


def test_zero_program_is_noop_and_untrusted_shapes_fail():
    state, *_ = episode()
    tape = torch.zeros(2, 5, w.STEPS, len(w.OPS))
    assert torch.equal(state.execute(tape), torch.zeros(2, 5, 16))
    with pytest.raises(ValueError, match="dimensions"):
        state.execute(tape[:, :, :-1])
    tape[:, :, -1, w.OPS.index("contrast")] = 1.0
    assert state.execute(tape).abs().sum() > 0


def test_writer_cannot_call_solver(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("the learned path used a numerical solver")

    monkeypatch.setattr(bench.f, "ridge", fail)
    monkeypatch.setattr(bench.f, "apply_update", fail)
    monkeypatch.setattr(torch.linalg, "solve", fail)
    state, *_ = episode()
    model = w.Writer(Decoder((32, 2, 4, 64, 24, 16), 24)).eval()
    with torch.inference_mode():
        delta, tape = bench.run_program(model, state, "cpu")
        assert delta.abs().sum() > 0
        assert torch.equal(state.execute(tape), delta)
        with pytest.raises(ValueError, match="nonfinite"):
            bench.run_program(lambda _: torch.full_like(tape, float("nan")), state, "cpu")


def test_meta_loss_reaches_transformer_but_not_earlier_blocks():
    model = w.Writer(Decoder((32, 2, 4, 64, 24, 16), 24))
    state, y, query, held = episode()
    delta = state.execute(model(state.features))
    w.objective(state, delta, y, query, held).backward()
    assert all(p.grad is None for p in model.core.blk[0].parameters())
    assert model.core.blk[-1].ffn_down.weight.grad.abs().sum() > 0
    assert model.emit.weight.grad.abs().sum() > 0


def test_weight_program_tracks_a_permutation_of_hidden_channels():
    gen = torch.Generator().manual_seed(195)
    x, y, gaps, guard, _, _ = w.synthetic(gen, 3, 17, 5, "cpu")
    indices = torch.randperm(17, generator=gen)
    left = w.Operands(x, y, gaps, guard, 5)
    right = w.Operands(x[:, :, indices], y, gaps, guard[:, :, indices], 5)
    torch.testing.assert_close(left.features, right.features)
    tape = torch.randn(3, 5, w.STEPS, len(w.OPS), generator=gen) * 0.2
    torch.testing.assert_close(left.execute(tape)[:, :, indices], right.execute(tape))


@pytest.mark.parametrize("kind", ["compare", "route"])
def test_algorithm_pairs_are_fresh_and_balanced(kind):
    train, test = (bench.paired_tasks(kind, flag) for flag in (False, True))
    assert len(dict(train)) == len(dict(test)) == 128
    assert not set(dict(train)).intersection(dict(test))
    for split in (train, test):
        for (_, a), (_, b) in zip(split[::2], split[1::2], strict=True):
            assert {a, b} == {"A", "B"}


def test_circuit_examples_share_inputs_and_do_not_reveal_the_hidden_state():
    x, y = machine.examples(torch.Generator().manual_seed(17), 1, 6, 41, induce.NAMED)
    assert torch.equal(x, x[:1].expand_as(x))
    assert y.shape == x.shape[:-1]
    assert torch.equal(induce.traces(induce.references(), x.long()), y)


def test_equivalence_checks_reachable_carry_states_only():
    add = induce.references()[0].tolist()
    assert machine.equivalent(add, "add")
    add[0][1][0] ^= 1
    assert not machine.equivalent(add, "add")
    assert not induce.same(add, induce.references()[0].tolist())
    copy = induce.references()[-1].tolist()
    copy[0][1][0] ^= 1
    assert machine.equivalent(copy, "copy")
    assert induce.same(copy, induce.references()[-1].tolist())


def test_induction_split_excludes_even_behavioral_duplicates():
    train, test, named = induce.split()
    assert (len(train), len(test), len(named)) == (55549, 2048, 7)
    # Every task has a distinct I/O signature even after discarding all latent states.
    demos = induce.demonstrations(torch.cat([train, test, named]))
    assert len(set(map(bytes, demos.to(torch.int8).numpy()))) == len(demos)


def test_family_split_hides_whole_first_digit_functions():
    train, test, named = induce.split(family=True)

    def patterns(tables):
        return set(map(tuple, tables[:, :, 0, 0].tolist()))

    assert (len(train), len(test)) == (43200, 14397)
    assert patterns(test) == patterns(named)
    assert not patterns(train).intersection(patterns(test))


def test_machine_writer_emits_independent_executable_weights():
    model = machine.MachineWriter(Decoder((32, 2, 4, 64, 24, 16), 24), adjacent=True)
    x, y = machine.examples(torch.Generator().manual_seed(54), 1, machine.BITS, 16)
    weights = model(x[:, :12], y[:, :12])
    assert weights.shape == (4, 98)
    pred = machine.execute(weights, x[:, 12:], hard=False)
    torch.nn.functional.binary_cross_entropy(pred, y[:, 12:]).backward()
    assert model.emit.weight.grad.abs().sum() > 0
    hard = machine.execute(weights.detach(), x[:, 12:], hard=True)
    assert hard.shape == y[:, 12:].shape
    assert ((hard == 1) | (hard == 0)).all()
