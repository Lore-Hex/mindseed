# SPDX-License-Identifier: Apache-2.0
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
torch = pytest.importorskip("torch")
import edit_facts as cli
import openwsp_facts as f


class Subject:
    def __init__(self):
        self.head = torch.nn.Linear(4, 16, bias=False)
        self.embedding = torch.nn.Embedding(16, 4)
        self.head.weight = self.embedding.weight

    def get_input_embeddings(self):
        return self.embedding

    def get_output_embeddings(self):
        return self.head


class Tok:
    eos_token_id = 9
    all_special_ids = (8, 9)
    padding_side = "left"

    def encode(self, text, **kwargs):
        if "<eos>" in text:
            return [9]
        return [2, 3] if text == "Bellford" else [4, 5, 6]

    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"]

    def pad(self, batch, **kwargs):
        class Batch(dict):
            def to(self, device):
                return self

        seq = [r["input_ids"] for r in batch]
        width = max(map(len, seq))
        return Batch(input_ids=torch.tensor([[0] * (width - len(row)) + row for row in seq]))


def test_grading_refuses_same_tokenized_prompt():
    f.ensure_unseen(Tok(), ["new prompt"], {(2, 3)})
    with pytest.raises(ValueError, match="overlap"):
        f.ensure_unseen(Tok(), ["seen prompt"], {(4, 5, 6)})


def test_teacher_forcing_uses_last_prompt_state_and_each_continuation():
    rows = f.precise_rows(Tok(), [("capital of Noverin", "Bellford")])
    assert ([4, 5, 6, 2, 3], [2, 3, 9]) in rows
    assert ([4, 5, 6], [-1]) in rows
    model = SimpleNamespace(
        device="cpu",
        model=lambda input_ids, **_: SimpleNamespace(last_hidden_state=input_ids.unsqueeze(-1)),
    )
    x = f.precise_features(model, Tok(), rows)
    assert x[:, 0].tolist() == [v for ids, labels in rows for v in ids[-len(labels) :]]


@pytest.mark.parametrize(
    "facts",
    [
        [],
        [("Lon", "x"), ("lon", "y")],
        [("  ", "x")],
        [("foo\nbar", "x")],
        [("x", "<eos>")],
        [("<eos>", "x")],
        [("x", "")],
    ],
)
def test_reject_ambiguous_or_invalid_inputs(facts):
    with pytest.raises(ValueError):
        f.precise_rows(Tok(), facts)


def test_reject_malformed_pairs(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('[["one", 2]]')
    with pytest.raises(ValueError):
        cli.read_facts(path)


@pytest.mark.parametrize("protect", [[], ["protected question"]])
def test_failed_checks_do_not_write_or_leave_changes(monkeypatch, tmp_path, protect):
    subject = Subject()
    original = subject.embedding.weight
    old = original.clone()
    monkeypatch.setattr(f, "load_subject", lambda _: (subject, Tok()))
    monkeypatch.setattr(cli, "Controller", lambda *_: object())

    def generate(model, *_):
        return ["base" if model.head.weight is original else "wrong answer"]

    monkeypatch.setattr(f, "generate_raw", generate)

    def edit(model, *_, protect):
        assert protect == args.protect
        assert model.head.weight is not original
        before = model.head.weight[0:1].clone()
        model.head.weight[0].fill_(5)
        assert torch.equal(model.embedding.weight, old)
        return torch.tensor([0]), before, {"accepted": True}

    monkeypatch.setattr(f, "edit", edit)
    path = tmp_path / "input.json"
    path.write_text('[["capital of Noverin", "Bellford"]]')
    args = SimpleNamespace(
        facts=path,
        build="x",
        tokenizer=None,
        device="cpu",
        ask=["where?"],
        protect=protect,
        check=[],
        save=tmp_path / "patch",
        transfer=False,
    )
    with pytest.raises(ValueError, match="protected reply" if protect else "not saving"):
        cli.run(args)
    assert not args.save.exists()
    assert subject.head.weight is original and torch.equal(original, old)


def test_patch_round_trip_rejects_wrong_model_and_restores_on_error(tmp_path):
    pytest.importorskip("safetensors.torch")
    subject = Subject()
    original = subject.embedding.weight
    path = tmp_path / "mine.safetensors"
    indices = torch.tensor([2, 7])
    edited = original.detach().clone()
    edited[indices] = 4
    cli.save_rows(path, edited, indices, False)
    with pytest.raises(FileExistsError):
        cli.save_rows(path, original, indices, False)
    with pytest.raises(ValueError, match="wrong base"), cli.load_rows(path, subject, True):
        pytest.fail("wrong subject accepted")
    with pytest.raises(RuntimeError, match="abort"), cli.load_rows(path, subject, False):
        assert torch.equal(subject.head.weight, edited)
        assert not torch.equal(subject.embedding.weight, edited)
        raise RuntimeError("abort")
    assert subject.head.weight is original
    bad = tmp_path / "bad.safetensors"
    cli.save_rows(bad, edited, torch.tensor([7, 7]), False)
    with pytest.raises(ValueError, match="invalid patch"), cli.load_rows(bad, subject, False):
        pytest.fail("duplicate indices accepted")
