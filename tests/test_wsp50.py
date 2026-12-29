# SPDX-License-Identifier: Apache-2.0
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
torch = pytest.importorskip("torch")
pytest.importorskip("gguf")
pytest.importorskip("sentencepiece")

import score_wsp50 as score
import train_wsp50 as sft


def test_masked_windows_keep_each_output_once():
    examples = [([1, 2], [3, 4]), ([1, 5, 6], list(range(20, 68))), ([1] * 18, [77])]
    bank = list(sft.windows(examples, length=16))
    assert all(len(x) == len(y) == 16 for x, y in bank)
    actual = [(a, b) for x, y in bank for a, b in zip(x, y, strict=True) if b != sft.MASK]
    expected = [
        (a, b)
        for prefix, answers in examples
        for a, b in zip([prefix[-1]] + answers[:-1], answers, strict=True)
    ]
    assert actual == expected


@torch.no_grad()
def test_batched_cache_matches_full_decoder_without_padding():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(139)
        model = sft.train.Decoder((32, 2, 4, 64, 64, 32), 64).eval()
        ids = torch.randint(1, 64, (3, 11))
        pad = torch.tensor([0, 1, 4])
        cache = []
        for start, end in ((0, 8), (8, 9), (9, 10), (10, 11)):
            logits = score.cached_step(model, ids[:, start:end], pad, cache, start)
            expected = torch.cat(
                [model(row[None, n:end])[:, -1] for row, n in zip(ids, pad, strict=True)]
            )
            torch.testing.assert_close(logits, expected, rtol=1e-5, atol=1e-5)


def test_construction_grade_uses_behavior_not_the_text_label():
    row = {"task": "construct", "n_inputs": 2, "n_hidden": 2, "answer": "FFFT"}
    assert score.correct(row, "W1=[[1,1]];b1=[-1];W2=[[1]];b2=[0]")
    assert not score.correct(row, "FFFT")
    assert not score.correct(row, "W1=[[1,1]];b1=[-1];W2=[[5]];b2=[0]")
    assert not score.correct(row, "W1=[[1,1]];b1=[-1];W2=[[true]];b2=[0]")
    assert not score.correct(row, "W1=[[1,1]];b1=[-1];W2=[[1]];b2=[0];run()")


def test_repair_must_fix_the_network():
    row = {
        "task": "repair_output",
        "n_inputs": 2,
        "n_hidden": 1,
        "answer": "W2[0][0]=1",
        "prompt": "W1 = [[1, 1]]\nb1 = [-1]\nW2 = [[0]]\nb2 = [0]\nF for 0: FFFT",
    }
    assert score.correct(row, row["answer"])
    assert not score.correct({**row, "answer": "b2[0]=1"}, "b2[0]=1")


def test_tool_syntax_is_bounded():
    assert score.command("1 0 write_relu 1 -1 2") == [13, 12, 25, 13, 11, 14]
    assert score.command("0 0 stop") == [12, 12, 26, 12, 12, 12]
    assert score.command("0 0 write_relu 1 -1 4") == [0] * 6
    assert score.command("0 0 stop; do something else") == [0] * 6
