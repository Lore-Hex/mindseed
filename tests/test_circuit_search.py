# SPDX-License-Identifier: Apache-2.0
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/wsp100/circuit-chains"
sys.path.insert(0, str(ROOT / "scripts"))
torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
pytest.importorskip("sentencepiece")
import circuit_search as search
import dial_writer as dial
import induce_machine as im
import program_english as cli
from machine_witness import canonical_minimal, witness

from mindseed.train import Decoder


def test_independent_carry_reference_and_three_adders():
    reference = cli.reference(DATA / "triple.json")
    for symbol, column in enumerate(reference[0].tolist()):
        for carry, pair in enumerate(column):
            total = symbol // 2 + 3 * (symbol % 2) + carry
            assert pair == [total % 2, total // 2]
    adder = im.references()[im.NAMED.index("add")]
    actual = search.cascade(adder.repeat(1, 3, 1, 1, 1))
    table = reference[0].tolist()
    assert witness(actual[0].tolist(), table) is None
    # This example needs four distinguishable states, not eight.
    assert canonical_minimal(table) is not None
    assert canonical_minimal(actual[0].tolist()) is None
    assert set((DATA / "triple.txt").read_text().splitlines()) <= set(dial.sentences(dial.TRAIN))


def test_invalid_reference_cannot_certify_a_program(tmp_path):
    path = tmp_path / "bad.json"
    for pair in ([0, -1], [0, 1], [True, 0], [2, 0], [0.0, 0]):
        path.write_text(json.dumps([[pair]] * 4))
        with pytest.raises(ValueError):
            cli.reference(path)


def test_compiled_cascade_and_direct_execution_agree():
    rng = torch.Generator().manual_seed(451)
    for depth in (1, 2, 3):
        weights = torch.randn(12, depth, 98, generator=rng)
        bits = torch.randint(2, (12, 1, 36, 2), generator=rng)
        expected = im.traces(search.visible(weights), bits)
        for w, pair, digits in zip(weights, bits, expected, strict=True):
            inputs = (2 * pair[0, :, 0] + pair[0, :, 1]).tolist()
            assert cli.execute(w, inputs) == "".join(map(str, reversed(digits[0].tolist())))


def test_delayed_upstream_failure():
    # Output the previous left bit: the observed error at step two
    # must be repaired in the upstream output at step one.
    delay = torch.tensor([[[0, s // 2], [1, s // 2]] for s in range(4)])[None, None]
    zeros = torch.zeros(1, 3, dtype=torch.long)
    answers = torch.tensor([[0, 1, 0]])
    assert search.locate(delay, zeros, zeros, torch.tensor([2]), answers).item() == 1


def test_history_avoids_rebreaking_an_earlier_example():
    # Constant one fixes the newest example but breaks the first. Copy left
    # satisfies both. A padded output after the second prefix must be ignored.
    ones = [[[1, 0]] for _ in range(4)]
    left = [[[s // 2, 0]] for s in range(4)]
    tables = torch.tensor([[ones, left]])
    x = torch.tensor([[[0, 2], [3, 0]]])
    y = torch.tensor([[[0, 1], [1, 1]]])
    errors = search.replay(tables, x, y, torch.tensor([[2, 1]]))
    assert errors.tolist() == [[[1, 0], [0, 0]]]
    assert search.choose(errors[:, :, -1:]).item() == 0
    penalty = torch.tensor([[0.0, 10.0]])
    assert search.choose(errors, penalty).item() == 1
    assert search.choose(errors[:, :, -1:], penalty.flip(1)).item() == 1


def test_dial_family_and_language_separation():
    rng = torch.Generator().manual_seed(12)
    for held in (False, True):
        values = dial.patterns(dial.sample(rng, 1024, held=held))
        assert all((v in dial.FAMILIES) == held for v in values.tolist())
    assert set(dial.sentences(dial.TRAIN)).isdisjoint(dial.sentences((6, 7)))


def test_dial_learns_from_visible_digits_and_is_clause_order_invariant():
    model = dial.DialWriter(Decoder((32, 2, 4, 64, 24, 16), 24))
    x = torch.randn(5, 16, 96)
    weights, _, logits = model(x)
    assert weights.shape == (5, 259)
    torch.testing.assert_close(weights, model(x.flip(1))[0], atol=1e-5, rtol=1e-5)
    head = dial.DialSearch(model)
    torch.testing.assert_close(weights, head.weights(logits.reshape(5, 1, -1)))
    target = dial.sample(torch.Generator().manual_seed(55), 5, held=False)
    dial.behavioral_loss(weights, target).backward()
    for layer in (model.emit, model.read[-1]):
        grad = layer.weight.grad
        assert grad.isfinite().all() and grad.abs().sum() > 0
    assert model.core.token_embd.weight.grad is None
