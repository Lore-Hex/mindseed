# SPDX-License-Identifier: Apache-2.0
import random
import sys
from itertools import islice, pairwise
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
torch = pytest.importorskip("torch")
pytest.importorskip("gguf")
pytest.importorskip("sentencepiece")

import prepare_wsp_mix as mix
from prepare_wsp_mix import score, wsp


def test_exact_fit_can_replace_an_early_length_without_truncation():
    records = ["ab", "cde", "fghi"]
    assert mix.fit(records, 7) == ["fghi", "cde"]
    with pytest.raises(ValueError, match="missing"):
        mix.fit(records, 11)


def test_history_tracks_active_rows_and_resets_between_tasks(monkeypatch):
    prompts = []

    class Tokens:
        def encode(self, texts, *, add_bos=False, add_eos=False):
            return [[1, i] if add_bos else [9, i, 2] for i in range(len(texts))]

    def generate(model, tok, enc, limit):
        prompts.append(enc)
        return ["0 0 stop", "0 0 write_relu 1 0 2"][:len(enc)]

    def evaluate(policy, bank, seed, *, indexed, **opts):
        assert indexed
        policy(torch.zeros(2, 8), torch.tensor([0, 1]))
        policy(torch.zeros(1, 8), torch.tensor([1]))

    monkeypatch.setattr(score, "generate_ids", generate)
    monkeypatch.setattr(wsp, "evaluate", evaluate)
    score.interactive(None, Tokens(), history=True)
    assert prompts == [[[1, 0], [1, 1]], [[1, 1, 9, 1, 2, 1, 0]]] * 2
    with pytest.raises(ValueError):
        score.interactive(None, Tokens(), history=True, stop_on_match=True)


def test_construct_both_polarities():
    for bits in ["TFFT", "TTTTTFTT", "FFFTFFFFTTTTFFTF"]:
        net = score.parse_net(mix.construct(bits))
        assert score.table(net, len(bits).bit_length() - 1, len(bits) // 2) == bits
    for bits in ["FFFF", "FFFFT", "1010"]:
        with pytest.raises(ValueError):
            mix.construct(bits)


def test_corrections_are_solvable_without_held_states():
    _, held, harder = wsp.problems()
    blocked = {tuple(r) for r in wsp.response(torch.cat([held, harder])).tolist()}
    starts = set()
    for path in islice(mix.trajectories(random.Random(72)), 256):
        assert 3 <= len(path) <= 8
        assert path[0][0] not in starts
        starts.add(path[0][0])
        assert path[-1] == ((0,) * 8, "0 0 stop")
        for (state, text), (after, _) in pairwise(path):
            assert state not in blocked
            u, v, op, a, b, g = score.command(text)
            assert op == wsp.WRITE
            assert [u - wsp.LIMIT, v - wsp.LIMIT] == [
                state[0] + state[3] - state[4], state[0] + state[2] - state[5]]
            delta = (wsp.PROBES @ (torch.tensor([a, b]) - wsp.LIMIT)).relu() * (g - wsp.LIMIT)
            assert (torch.tensor(state) - delta).tolist() == list(after)
