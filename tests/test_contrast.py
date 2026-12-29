# SPDX-License-Identifier: Apache-2.0
import itertools
import random
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_generated_stories_change_evidence_not_the_question():
    import prepare_contrast as contrast

    for i, pair in enumerate(itertools.islice(contrast.stories(random.Random(381)), 400)):
        (a, x), (b, y) = pair
        assert a != b and x != y and sorted(a.split()) == sorted(b.split())
        assert a.split("\nQuestion:")[1] == b.split("\nQuestion:")[1]
        for prompt, answer in pair:
            text, question = prompt.split("\nQuestion:")
            (key,) = [
                s
                for s in (contrast.LABELS if i % 4 == 3 else contrast.NAMES)
                if re.search(rf"\b{s}\b", question)
            ]
            if i % 4 == 1:
                site = re.search(rf"{key} worked at (\w+)", text)[1]
                assert any(site in line and answer in line for line in text.split("."))
            else:
                assert any(key in line and answer in line for line in text.split(".")[1:])


def test_reader_twins_follow_the_request_not_the_first_answer(monkeypatch):
    import prepare_contrast as contrast

    questions = {"When?": "Tuesday", "Where?": "Rome", "Who?": "Jo"}

    def source(path):
        for question, answer in questions.items():
            yield f"[Title] Jo left Rome on Tuesday.\nQuestion: {question}\nAnswer:", [answer]

    monkeypatch.setattr(contrast.reader, "questions", source)
    pairs = list(contrast.readings(None, random.Random(19)))
    assert len(pairs) == 3
    for pair in pairs:
        assert pair[0][1] != pair[1][1]
        for prompt, answer in pair:
            _, first, second, request, _ = prompt.splitlines()
            (name,) = [n for n in contrast.NAMES if n in request]
            assigned = dict(line.split(": ") for line in (first, second))
            assert questions[assigned[name]] == answer


@pytest.mark.parametrize("mode", ["ordered", "signed", "ridge_signed"])
def test_support_and_query_disjoint_and_child_is_standalone(mode):
    torch = pytest.importorskip("torch")
    import compiler_bench as bench

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        net = bench.compiler()
        for kind in bench.EVAL:
            x, y, query, gold = bench.tasks(kind, 3, torch.Generator().manual_seed(13))
            assert not (x[:, :, None] == query[:, None]).all(-1).any()
            assert gold.shape == y.shape
        captured = []
        hook = net.register_forward_hook(lambda module, args, out: captured.append(out.detach()))
        params = bench.generate(net, "cpu", x, y, mode)
        hook.remove()
        assert params.shape == (len(x), 1153)
        context = bench.summary(x, y, True)
        if mode == "ridge_signed":
            context[:, :16] = bench.fit_linear(x, y)
        oriented = (
            query if mode == "ordered" else query * torch.where(context[:, None, :16] < 0, -1, 1)
        )
        strength = context[:, :16].abs()
        for ends in bench.PAIRS:
            strength.scatter_reduce_(1, ends.expand(len(x), -1), context[:, 16:].abs(), "amax")
        order = strength.argsort(1, descending=True)
        expected = bench.child(captured[0], oriented.gather(2, order[:, None].expand_as(query)))
        actual = bench.child(params, query)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        actual.square().mean().backward()
        assert net[0].weight.grad.abs().max() > 0
        detached = params.detach().clone()
        del net
        torch.testing.assert_close(bench.child(detached, query), actual)
