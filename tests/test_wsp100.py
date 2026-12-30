# SPDX-License-Identifier: Apache-2.0
import itertools
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_8gpu as gpu


@pytest.mark.parametrize("recipe", [gpu.WSP100, gpu.RESTARTS])
def test_separate_pinned_public_recipe(recipe):
    assert gpu.public_root(gpu.RESTARTS) != gpu.public_root(gpu.WSP100)
    assert gpu.public_root(recipe) != gpu.public_root(gpu.CORRECTIONS)
    assert recipe in gpu.EXTRACT_RECIPES and gpu.CORRECTIONS not in gpu.EXTRACT_RECIPES
    args = ["cache-" + recipe, "kernels", "--public-mix", recipe, "--profile", "ms-100m"]
    assert gpu.parse_args(args).steps == 2 * gpu.STEPS
    for extra in (["--single"], ["--private-return"], ["--vector-loss"]):
        with pytest.raises(SystemExit):
            gpu.parse_args(args + extra)


def test_repeated_stops_stay_with_their_trajectories():
    pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    import prepare_wsp100 as mix

    stop = np.array([1, 2, mix.FLAG + 3], dtype="<u2")
    long = np.full(mix.WIDTH - 3, 5, "<u2")
    rows = list(mix.restart_windows([long, stop, stop, long, stop]))
    assert len(rows) == 3
    assert np.array_equal(rows[0][-3:], stop)
    assert np.array_equal(rows[1][:3], stop)
    assert np.array_equal(rows[2][:3], stop)
    assert (rows[2][3:] == 65535).all()
    with pytest.raises(ValueError):
        list(mix.restart_windows([np.zeros(mix.WIDTH + 1)]))


def test_restart_receipt_deadline(monkeypatch):
    import hashlib
    import json

    import correction_return as result

    monkeypatch.setattr(result, "PARAMETERS", 1)
    info = json.loads((Path(__file__).resolve().parents[1] / "data/wsp100/mixed/run.json").read_bytes())
    info.update(
        q8_bytes=5, parameters=1, recipe=gpu.RESTARTS, root=gpu.public_root(gpu.RESTARTS),
        sha256=hashlib.sha256(b"GGUF1").hexdigest(),
        midpoint_sha256=hashlib.sha256(b"GGUF2").hexdigest(),
    )
    payload = b"\nGGUF1GGUF2"
    assert result.unpack(json.dumps(info).encode() + payload, gpu.RESTARTS)[1] == (b"GGUF2", b"GGUF1")
    info["train_seconds"] = 360
    with pytest.raises(ValueError, match="wrong public"):
        result.unpack(json.dumps(info).encode() + payload, gpu.RESTARTS)


def test_markers_do_not_leak_into_input_or_masked_tail():
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    ids = np.array([[[1, 2, gpu.VOCAB + 3, gpu.VOCAB + 4, 5]]], dtype=np.int16)
    batches = gpu.DeviceBatches(ids, np.array([[3]], dtype=np.int32), "cpu")
    x = torch.empty((1, 4), dtype=torch.long)
    y = torch.empty_like(x)
    w = torch.empty_like(x, dtype=torch.bfloat16)
    batches.copy(0, x, y, w)
    assert x.tolist() == [[1, 2, 3, 4]]
    assert y.tolist() == [[2, 3, 4, -100]]
    assert w.tolist() == [[1, 32, 32, 1]]


def test_flat_clip_preserves_adamw_updates_and_latches_failure():
    torch = pytest.importorskip("torch")
    gen = torch.Generator().manual_seed(12)
    ref = [torch.nn.Parameter(torch.randn(n, generator=gen)) for n in (8, 16, 32)]
    test = [torch.nn.Parameter(p.detach().clone()) for p in ref]
    options = {"lr": 0.0006, "betas": (0.9, 0.95), "weight_decay": 0.1}
    a, b = (torch.optim.AdamW(ps, **options) for ps in (ref, test))
    valid = torch.tensor(True)
    for scale in [0.01, 1.0, gpu.GLOBAL_BATCH / (gpu.BUDGET % gpu.GLOBAL_BATCH)]:
        flat = torch.randn(56, generator=gen) * scale
        for x, y, g in zip(ref, test, flat.split([8, 16, 32]), strict=True):
            x.grad = g.clone()
            y.grad = g
        torch.nn.utils.clip_grad_norm_(ref, 1.0, error_if_nonfinite=True)
        gpu.clip_flat(flat, valid)
        assert valid.item()
        a.step()
        b.step()
        for x, y in zip(ref, test, strict=True):
            torch.testing.assert_close(x.grad, y.grad)
            torch.testing.assert_close(x, y)
            torch.testing.assert_close(a.state[x], b.state[y])
    gpu.clip_flat(torch.tensor([float("nan")]), valid)
    gpu.clip_flat(torch.ones(4), valid)
    assert not valid.item()


def test_paired_requests_and_cancelled_proposals():
    pytest.importorskip("torch")
    pytest.importorskip("sentencepiece")
    import prepare_wsp100 as mix

    samples = mix.corrections_stream(random.Random(mix.SEED))
    for pos, neg in itertools.batched(itertools.islice(samples, 400), 2):
        entity, key, old, new = pos[1].split(" | ")
        assert entity in pos[0] and entity in neg[0]
        assert old in pos[0] and new in pos[0] and old != new
        assert key in mix.ALIASES and neg[1] == "skip"
        assert pos[0] != neg[0]
