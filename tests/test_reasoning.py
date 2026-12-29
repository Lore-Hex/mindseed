# SPDX-License-Identifier: Apache-2.0
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_8gpu as gpu
import prepare_reasoning as prep
import transfer_pair

from mindseed import pack


def test_rewrites_and_short_answer_controls():
    row = {"rollout_results": [{"text": "Question?" * 40, "finish_reason": "stop"}],
           "language": "en", "text": "application orbital velocity"}
    assert prep.rewrite(row, "faq") is None
    row["rollout_results"][0]["text"] += "This application uses orbital velocity."
    assert prep.rewrite(row, "faq")
    row["rollout_results"][0]["finish_reason"] = "length"
    assert prep.rewrite(row, "faq") is None
    stats = Counter()
    selected = prep.select(iter([range(n) for n in [7, 9, 10]]), 17, stats, 1)
    assert [len(x) for x in selected] == [7, 10]
    with pytest.raises(ValueError, match="insufficient"):
        prep.select(iter([range(1)]), 5, Counter(), 3)


def test_guarded_pair_transport(tmp_path, monkeypatch):
    for name, number in (("GPUS", 1), ("STEPS", 2), ("ROWS", 3), ("LENGTH", 4)):
        monkeypatch.setattr(gpu, name, number)
    for i, name in enumerate(("format", "reason")):
        folder = tmp_path / name
        other = tmp_path / ("cache-" + name)
        folder.mkdir()
        other.mkdir()
        tokens = np.arange(30, dtype="<i2")
        tokens[10] += i
        raw = np.full(6, 4, dtype="<i4").tobytes() + tokens.tobytes()
        (folder / "rank-0.bin").write_bytes(raw)
        manifest = pack.canonical([pack.digest(raw)])
        (folder / "ranks.json").write_bytes(manifest)
        (other / "ranks.json").write_bytes(manifest)
        monkeypatch.setitem(gpu.PUBLIC_RANKS, name, pack.digest(manifest))
        monkeypatch.setitem(gpu.RANK_PINS, gpu.public_root(name), pack.digest(manifest))
    transfer_pair.encode(tmp_path, 0)
    transfer_pair.decode(tmp_path, 0)
    for name in ("format", "reason"):
        assert ((tmp_path / ("cache-" + name) / "rank-0.bin").read_bytes()
                == (tmp_path / name / "rank-0.bin").read_bytes())
    (tmp_path / "cache-reason" / "ranks.json").write_bytes(b"[]")
    with pytest.raises(ValueError, match="unexpected destination"):
        transfer_pair.decode(tmp_path, 0)
    with pytest.raises(ValueError, match="invalid substitution"):
        transfer_pair.restore(np.empty((2, 3)), np.array([1, 1]), np.zeros((2, 3)))


def test_extra_structured_material_only_replaces_unused_full_web_rows():
    labels = [prep.reader.WEB, prep.reader.QA]
    plan = (np.array([[0, 1, 0, 0, 0, 0]]), None, np.array([[1024, 1024, 100, 1024, 1024, 1024]]))
    original, new = prep.placements(plan, labels, [1], 2, 2, extend=True)
    assert set(original) | set(new) == {0, 3, 4, 5}
    with pytest.raises(ValueError, match="not enough full web"):
        prep.placements(plan, labels, [1], 2, 3, extend=True)


def test_format_200_hardware_profiles():
    command = ["cache", "kernels", "--public-mix", "format-200"]
    multi = gpu.parse_args(command)
    assert multi.fused_qk and not multi.single and multi.public_mix in gpu.BOOT_RECIPES
    assert multi.public_mix in gpu.EXTRACT_RECIPES and multi.public_mix not in gpu.REFUSAL_WEIGHTS
    options = ["--single-b300", "--gpu-ordered-at", "1000"]
    single = gpu.parse_args(command + options)
    assert single.single and single.single_b300 and not single.fused_qk and single.rank_cache
    assert gpu.seconds_left(1000, 1100) == 3490
    assert gpu.seconds_left(1000, 4589.9) == 1
    for now in (999, 4590, 4600):
        with pytest.raises(ValueError):
            gpu.seconds_left(1000, now)
    with pytest.raises(SystemExit):
        gpu.parse_args(command + ["--single-b300"])
    for flag in ("--single", "--private-return", "--fused-qk"):
        with pytest.raises(SystemExit):
            gpu.parse_args(command + options + [flag])


def test_pair_isolation(tmp_path, monkeypatch):
    pytest.importorskip("nacl.public")
    import public_boot

    calls = []
    monkeypatch.setattr(public_boot, "ROOT", tmp_path)
    monkeypatch.setattr(public_boot, "RAM", tmp_path)
    monkeypatch.setattr(public_boot, "SEALED", tmp_path / "sealed")
    monkeypatch.setattr(public_boot, "train_once", lambda *a: calls.append(a))
    for name in ("format", "reason"):
        (tmp_path / f"recipient-{name}.pub").write_bytes(b"a"*32)
        spec = gpu.parse_args(["cache", "kernels", "--public-mix", name])
        assert spec.rank_cache and spec.fused_qk and name in gpu.EXTRACT_RECIPES
        assert name not in gpu.REFUSAL_WEIGHTS
    with pytest.raises(RuntimeError, match="duplicate"):
        public_boot.run_jobs(("format", "reason"))
    assert not calls
    (tmp_path / "recipient-reason.pub").write_bytes(b"b"*32)
    marker = tmp_path / "ms-public-next"
    marker.write_bytes(b"bad")
    with pytest.raises(RuntimeError, match="stale"):
        public_boot.run_jobs(("format", "reason"))
    with pytest.raises(RuntimeError, match="invalid"):
        public_boot.wait_next()
    marker.unlink()
    starts = []
    monkeypatch.setattr(public_boot, "wait_next", lambda: starts.append(len(calls)))
    public_boot.run_jobs(("format", "reason"))
    assert starts == [1]
    assert [x[0] for x in calls] == ["format", "reason"]
    assert calls[0][2] != calls[1][2]


def test_format_trials():
    for name in gpu.FORMAT_TRIALS:
        assert (gpu.PUBLIC_RANKS[name] == gpu.PUBLIC_RANKS["format"]) == (name in gpu.FORMAT_CONTROLS)
    assert gpu.trial_rate(gpu.STEPS - 1, "format-floor") == pytest.approx(0.00018)
    assert gpu.trial_rate(gpu.STEPS - 1, "format") == pytest.approx(0.00006)
    assert len({gpu.public_root(n) for n in (*gpu.FORMAT_TRIALS, "format")}) == len(gpu.FORMAT_TRIALS) + 1
    for name in gpu.FORMAT_TRIALS:
        command = ["cache", "kernels", "--public-mix", name]
        assert gpu.parse_args(command).fused_qk
        for flag in ("--single", "--private-return"):
            with pytest.raises(SystemExit):
                gpu.parse_args(command + [flag])


def test_format_decoder_shapes_and_scale_folding():
    torch = pytest.importorskip("torch")
    from mindseed import train

    with torch.device("meta"):
        for name, count in [("format", 49297408), ("format-10", 49360640), ("format-14", 49234176)]:
            model = train.Decoder(gpu.trial_shape(name), 8192)
            assert sum(p.numel() for p in model.parameters()) == count
    model = train.Decoder((32, 3, 2, 64, 128, 32), 128)
    hooks = gpu.scale_blocks(model)
    gpu.fold_scales(model, hooks)
    for i, block in enumerate(model.blk, 1):
        assert block.ffn_norm.weight[0].item() == pytest.approx(i**-0.5)
        assert block.attn_norm.weight[0].item() == pytest.approx(i**-0.5)
        assert block.attn_q_norm.weight[0].item() == 1


def test_induction_initialization_matches_the_previous_key_without_freezing():
    torch = pytest.importorskip("torch")
    from mindseed import train

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = train.Decoder(gpu.trial_shape("format-induction"), 8192)
        output = model.output.weight.detach().clone()
        gpu.seed_induction(model)
        assert torch.equal(output, model.output.weight)
        assert all(p.requires_grad for p in model.parameters())
        # Last token repeats the second key, whose successor is at index 4.
        ids = torch.tensor([[1, 100, 200, 300, 400, 500, 600, 300]])
        x = model.token_embd(ids)
        for layer, expected in zip(model.blk[:2], (6, 4), strict=True):
            norm = layer.attn_norm(x)
            def rotate(matrix, gain, inputs=norm):
                head = matrix(inputs)[..., :64]
                return train.rotate(gain(head), model.cos[:8], model.sin[:8])
            q = rotate(layer.attn_q, layer.attn_q_norm)
            k = rotate(layer.attn_k, layer.attn_k_norm)
            assert (q[:, -1:] @ k.transpose(1, 2)).argmax().item() == expected
            x = layer(x, model.cos[:8], model.sin[:8])
        loss = model(ids).float().square().mean()
        loss.backward()
        assert torch.isfinite(loss)
        for layer in model.blk[:2]:
            grad = layer.attn_q.weight.grad[:64]
            assert torch.isfinite(grad).all() and grad.abs().max() > 0


def test_question_grouping_preserves_slots():
    import prepare_format_trials as trials

    data = ["ABC", "12345", "XYZ", "98765"]
    answers = {0: "yes", 1: "yes", 2: "no", 3: "no"}
    slots = [[0, 1], [2, 3]]
    order, pairs = trials.pair_slots(data, slots, answers, {"A": [0, 3], "B": [2, 1]})
    assert pairs == 2 and sorted(order) == [0, 1, 2, 3]
    assert [len(data[i]) for i in order] == [3, 5, 3, 5]
    assert {frozenset(order[:2]), frozenset(order[2:])} == {frozenset((0, 3)), frozenset((2, 1))}
    assert trials.pair_slots(data, slots, answers, {"A": [0, 1]})[1] == 0


def test_science_rejects_changed_archive(tmp_path):
    import prepare_format_trials as trials

    (tmp_path / trials.SOURCES["pressbooks_filtered"][1]).write_bytes(b"wrong")
    with pytest.raises(ValueError, match="wrong archive"):
        list(trials.lessons(tmp_path, None, Counter()))
