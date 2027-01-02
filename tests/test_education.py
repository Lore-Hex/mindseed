# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
from pathlib import Path

import pytest

from mindseed import cli, mix, pack, sizing

REPO = Path(__file__).resolve().parents[1]


def test_budget_plan(tmp_path):
    spec = json.loads((REPO / "data/mix.json").read_bytes())
    assert spec["targets"] == mix.TARGETS
    assert sum(mix.TARGETS.values()) == 1_000_000_000
    spec.update(sha256=spec["roots"], vocab_sha256="0" * 64)
    spec["root"] = pack.digest(pack.canonical(spec))
    (tmp_path / "mix.json").write_bytes(pack.canonical(spec))
    args = ["plan", str(tmp_path), "--mix", "--profile", "124m", "--steps"]
    plan = cli.execute(cli.parser().parse_args([*args, "244141"]))["plan"]
    assert plan["tokens"] == 1_000_000_000
    with pytest.raises(ValueError, match="repeat"):
        cli.execute(cli.parser().parse_args([*args, "244142"]))
    with pytest.raises(ValueError, match="root"):
        mix.load(tmp_path, "0" * 64)
    with pytest.raises(ValueError, match="token cache"):
        mix.verify(tmp_path, spec)

    spec.pop("root")
    spec["heldout_sha256"] = "1" * 64
    spec["root"] = pack.digest(pack.canonical(spec))
    (tmp_path / "mix.json").write_bytes(pack.canonical(spec))
    with pytest.raises(ValueError, match="selected profile"):
        cli.execute(cli.parser().parse_args([*args, "1"]))
    for profile, width in (("ms-50m", 512), ("ms-100m", 768)):
        args[4] = profile
        plan = cli.execute(cli.parser().parse_args([*args, "7630", "--batch", "128"]))["plan"]
        assert plan["tokens"] == 1_000_000_000 and plan["dims"][4] == 8192
        assert plan["dims"][0] == width


def test_rank_partition_matches_single_worker(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    import bench_8gpu as gpu

    targets = {"a": 65, "b": 10, "c": 2}
    streams = {"a": np.arange(66, dtype="<u2"), "b": np.arange(70, 81, dtype="<u2"),
               "c": np.arange(82, 85, dtype="<u2")}
    m = {"targets": targets, "sha256": {n: pack.digest(s.tobytes()) for n, s in streams.items()}}
    for name, ids in streams.items():
        ids.tofile(tmp_path / (name + ".u16"))
    parts = [gpu.stage(tmp_path, m, i, 2, rows=2, length=4) for i in range(8)]
    rows, valid = (np.concatenate(x, axis=1) for x in zip(*parts, strict=True))
    assert valid.sum() == sum(targets.values())
    assert not valid[-1, -1]
    for i, (reference, counts) in enumerate(mix.batches(streams, targets, 16, 4, 42)):
        assert valid[i, :len(counts)].tolist() == counts
        for j, n in enumerate(counts):
            np.testing.assert_array_equal(rows[i, j, :n+1], reference[j, :n+1])
            assert (rows[i, j, n+1:] == reference[j, n]).all()
        assert not rows[i, len(counts):].any()
    (tmp_path / "a.u16").write_bytes(bytes(132))
    with pytest.raises(ValueError, match="invalid training stream"):
        gpu.stage(tmp_path, m, 0, 2, rows=2, length=4)


def test_rank_cache_preserves_masks_and_rejects_changes(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    import bench_8gpu as gpu
    import prepare_ranks

    for name, value in (("ROWS", 2), ("LENGTH", 4), ("STEPS", 2)):
        monkeypatch.setattr(gpu, name, value)
    src, dest = tmp_path / "mix", tmp_path / "dest"
    src.mkdir()
    streams = {"a": np.arange(66, dtype="<u2"), "b": np.arange(12, dtype="<u2")}
    for name, values in streams.items():
        values.tofile(src / (name + ".u16"))
    m = {"root": "toy", "targets": {k: len(s)-1 for k, s in streams.items()},
         "sha256": {k: pack.digest(s.tobytes()) for k, s in streams.items()}}
    for filename, key in (("tokenizer.model", "vocab_sha256"), ("heldout.u16", "heldout_sha256")):
        (src / filename).write_bytes(b"toy")
        m[key] = pack.digest(b"toy")
    original = [gpu.stage(src, m, i, 2, rows=2, length=4) for i in range(8)]
    hashes = [pack.digest(n.astype("<i4").tobytes() + x.astype("<i2").tobytes())
              for x, n in original]
    with pytest.raises(ValueError, match="original loader"):
        prepare_ranks.prepare(src, dest, m)
    assert not dest.exists()
    monkeypatch.setitem(gpu.RANK_PINS, "toy", pack.digest(pack.canonical(hashes)))
    prepare_ranks.prepare(src, dest, m)
    for i, (x, n) in enumerate(original):
        for steps in (1, 2):
            data, counts = gpu.stage_cached(dest, m, i, steps)
            np.testing.assert_array_equal(data, x[:steps])
            np.testing.assert_array_equal(counts, n[:steps])
    first = dest / "rank-0.bin"
    raw = first.read_bytes()
    first.unlink()
    compressed = first.with_suffix(".bin.zst")
    compressed.write_bytes(pack.zstd.compress(raw))
    loaded, lengths = gpu.stage_cached(dest, m, 0, 2)
    np.testing.assert_array_equal(loaded, original[0][0])
    np.testing.assert_array_equal(lengths, original[0][1])
    for wrong in (bytes(len(raw)), raw[:-1], raw + b"!"):
        compressed.write_bytes(pack.zstd.compress(wrong))
        with pytest.raises(ValueError, match="integrity"):
            gpu.stage_cached(dest, m, 0, 2)
    compressed.write_bytes(pack.zstd.compress(raw))
    for bad in (raw[:-1], raw + b"!", bytes(len(raw)), (dest / "rank-1.bin").read_bytes()):
        first.write_bytes(bad)
        with pytest.raises(ValueError, match="integrity"):
            gpu.stage_cached(dest, m, 0, 1)
    hashes[0] = pack.digest(first.read_bytes())
    (dest / "ranks.json").write_bytes(pack.canonical(hashes))
    with pytest.raises(ValueError, match="unapproved"):
        gpu.stage_cached(dest, m, 0, 2)
    flags = ["mix", "kernels", "--rank-cache"]
    assert gpu.parse_args(flags).rank_cache
    for extra in (["--private-return"], ["--profile", "ms-100m"]):
        with pytest.raises(SystemExit):
            gpu.parse_args(flags + extra)


@pytest.mark.parametrize("padded", [False, True])
def test_compact_device_batches_match_dense_targets(monkeypatch, padded):
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    import bench_8gpu as gpu

    ids = np.arange(3 * 2 * 5, dtype=np.int16).reshape(3, 2, 5)
    ids[1, 0, 1] = gpu.VOCAB - 1
    valid = np.full((3, 2), 4, dtype=np.int32)
    if padded:
        valid[0, 1], valid[2, 0], valid[2, 1] = 1, 3, 0
    dense = torch.from_numpy(ids).long()
    expected = dense[:, :, 1:].contiguous()
    expected.masked_fill_(torch.arange(4) >= torch.from_numpy(valid)[:, :, None], -100)
    batches = gpu.DeviceBatches(ids, valid, "cpu")
    assert batches.data.dtype == torch.int16
    assert set(batches.padding) == ({0, 2} if padded else set())
    x = torch.empty((2, 4), dtype=torch.long)
    y = torch.empty_like(x)
    for index in (0, 2, 1, 2):
        batches.copy(index, x, y)
        assert torch.equal(x, dense[index, :, :-1])
        assert torch.equal(y, expected[index])
        y.fill_(-100)  # Replay checks modify labels in place, never the cached input.
    with pytest.raises(IndexError):
        batches.copy(-1, x, y)


def test_precompiled_kernel_rejects_substitution(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    import bench_8gpu as gpu

    (tmp_path / "loss-sm103.cubin").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="digest"):
        gpu.kernel_bytes(tmp_path, (10, 3))
    with pytest.raises(ValueError, match="precompiled"):
        gpu.kernel_bytes(tmp_path, (8, 0))
    (tmp_path / "loss-vec-sm103.cubin").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="digest"):
        gpu.kernel_bytes(tmp_path, (10, 3), vector=True)
    with pytest.raises(ValueError, match="SM103"):
        gpu.kernel_bytes(tmp_path, (10, 0), vector=True)
    (tmp_path / "qk-sm103.cubin").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="digest"):
        gpu.qk_bytes(tmp_path, (10, 3))
    with pytest.raises(ValueError, match="SM103"):
        gpu.qk_bytes(tmp_path, (10, 0))


def test_preload_requires_exact_device_code(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    import bench_8gpu as gpu

    monkeypatch.setattr(gpu, "QK_SM103", pack.digest(b"qk"))
    monkeypatch.setitem(gpu.KERNELS, (10, 3), pack.digest(b"loss"))
    (tmp_path / "loss-sm103.cubin").write_bytes(b"loss")
    with pytest.raises(ValueError, match="kernel set"):
        gpu.check_preload_kernels(tmp_path)
    qk = tmp_path / "qk-sm103.cubin"
    qk.write_bytes(b"qk")
    gpu.check_preload_kernels(tmp_path)
    qk.write_bytes(b"changed")
    with pytest.raises(ValueError, match="QK kernel digest"):
        gpu.check_preload_kernels(tmp_path)
    (tmp_path / "unapproved").touch()
    with pytest.raises(ValueError, match="kernel set"):
        gpu.check_preload_kernels(tmp_path)


def test_qk_benchmark_guards(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    import bench_8gpu as gpu

    flags = ["-", "kernels", "--synthetic", "--timings", "--steps", "128", "--fused-qk"]
    assert gpu.parse_args(flags).fused_qk
    full = ["mix", "kernels", "--rank-cache", "--fused-qk"]
    assert gpu.parse_args(full).steps == gpu.STEPS
    for mode in ("--private-return", "--vector-loss", "--classroom", "--timings", "--overlap-grad"):
        with pytest.raises(SystemExit):
            gpu.parse_args(full + [mode])
    for mode in ("--private-return", "--pack-projections", "--overlap-grad"):
        with pytest.raises(SystemExit):
            gpu.parse_args([*flags, mode])
    for extra in ([], ["--timings"], ["--private-return"], ["--steps", "128"]):
        with pytest.raises(SystemExit):
            gpu.parse_args(["mix", "kernels", "--fused-qk", *extra])


@pytest.mark.parametrize("current, launch_status", [(None, 0), (None, 201), (42, 0), (43, 0)])
@pytest.mark.parametrize("heads", [8, 12])
def test_qk_launch_context(monkeypatch, current, launch_status, heads):
    import ctypes as c
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    from bench_8gpu import check
    from fused_qk import FusedQK

    stack = [current]
    events = []

    def get(out):
        c.cast(out, c.POINTER(c.c_void_p))[0] = stack[-1]
        return 0

    def push(ctx):
        stack.append(ctx.value)
        events.append("push")
        return 0

    def pop(out):
        get(out)
        stack.pop()
        events.append("pop")
        return 0

    def launch(*args):
        assert stack[-1] == 42
        assert args[4] == heads * 32
        events.append("launch")
        return launch_status

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace(cuda_stream=0))
    kernel = object.__new__(FusedQK)
    kernel.heads = heads
    kernel.device, kernel.check, kernel.context = 0, check, c.c_void_p(42)
    kernel.driver = SimpleNamespace(cuCtxGetCurrent=get, cuCtxPushCurrent_v2=push,
                                    cuCtxPopCurrent_v2=pop, cuLaunchKernel=launch)
    if launch_status or current == 43:
        with pytest.raises(RuntimeError, match="CUDA"):
            kernel.launch(None, 1, ())
    else:
        kernel.launch(None, 1, ())
    assert stack == [current]
    assert events == {None: ["push", "launch", "pop"], 42: ["launch"], 43: []}[current]


def test_qk_layout_and_decoder(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    from fused_qk import validate

    from mindseed import train

    q = torch.randn(2, 17, 512).bfloat16()
    w = torch.ones(64)
    table = torch.randn(17, 32)
    valid = [q, q, w, w, table, table]
    validate(*valid)
    for i, bad in enumerate([q.float(), q[:, :, :64], w[:32], w.bfloat16(),
                             table[:1], table.clone().requires_grad_()]):
        inputs = valid.copy()
        inputs[i] = bad
        with pytest.raises(ValueError, match="QK"):
            validate(*inputs)
    layer = train.Block(512, 8, 1536)
    x = torch.randn(2, 17, 512)
    ref = layer(x, table, table)
    expected = torch.autograd.grad(ref.sum(), tuple(layer.parameters()))
    names = list(layer.state_dict())

    def candidate(q, k, wq, wk, cos, sin):
        return tuple(train.rotate(torch.nn.functional.rms_norm(
            t.view(2, 17, 8, 64).transpose(1, 2), (64,), w, train.EPS), cos, sin)
            for t, w in ((q, wq), (k, wk)))

    layer.fused_qk = candidate
    out = layer(x, table, table)
    torch.testing.assert_close(out, ref)
    torch.testing.assert_close(torch.autograd.grad(out.sum(), tuple(layer.parameters())), expected)
    assert list(layer.state_dict()) == names


def test_synthetic_timing_never_loads_or_returns_a_model(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    import bench_8gpu as gpu

    flags = ["-", "kernels", "--synthetic", "--timings", "--steps", "40"]
    assert gpu.parse_args(flags).synthetic
    for extra in (["--private-return"], ["--classroom"], ["--rank-cache"], ["--steps", "257"],
                  ["--profile", "ms-100m"]):
        with pytest.raises(SystemExit):
            gpu.parse_args(flags + extra)
    with pytest.raises(SystemExit):
        gpu.parse_args(["mix", *flags[1:]])
    np = pytest.importorskip("numpy")
    a, valid = gpu.synthetic_batches(0, 2)
    assert a.shape == (2, gpu.ROWS, gpu.LENGTH + 1) and a.dtype == np.int16
    assert a.min() >= 0 and a.max() < gpu.VOCAB
    assert (valid == gpu.LENGTH).all()
    assert np.array_equal(a, gpu.synthetic_batches(0, 2)[0])
    assert not np.array_equal(a, gpu.synthetic_batches(1, 2)[0])


def test_replay_detects_corruption_in_one_small_norm(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    from fused_qk import check_replay

    from mindseed import train

    model = train.Decoder((128, 2, 2, 128, 64, 8), 64)
    baseline = torch.ones(sum(p.numel() for p in model.parameters()))
    replay = baseline.clone()
    errors = {}
    check_replay(model, replay, baseline, errors)
    assert errors == {"model": 0.0, "max_norm_weight": 0.0}
    start = 0
    for name, p in model.named_parameters():
        if name.endswith("attn_k_norm.weight"):
            replay[start] = 0
            break
        start += p.numel()
    assert (replay - baseline).norm() / baseline.norm() < 0.003
    with pytest.raises(ValueError, match="max_norm_weight"):
        check_replay(model, replay, baseline, errors)


def test_ms50_measured_kernel_pair_is_fixed(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    import bench_8gpu as gpu

    inputs = ["mix", "kernels"]
    default = gpu.parse_args([*inputs, "--private-return"])
    assert default.fused_qk and not gpu.parse_args(inputs).fused_qk
    assert default.steps == 7630 and not (default.vector_loss or default.timings or default.overlap_grad)
    for invalid in (["--steps", "7629"], ["--profile", "ms-100m"], ["--classroom"]):
        with pytest.raises(SystemExit):
            gpu.parse_args([*inputs, "--private-return", *invalid])
    trial = gpu.parse_args([*inputs, "--steps", "40", "--timings", "--vector-loss", "--overlap-grad"])
    assert trial.vector_loss and trial.timings and trial.overlap_grad and trial.profile == "ms-50m"
    for mode in ("--timings", "--vector-loss", "--overlap-grad"):
        for extra in (["--private-return"], ["--profile", "ms-100m"]):
            with pytest.raises(SystemExit):
                gpu.parse_args([*inputs, mode, *extra])
    with pytest.raises(SystemExit):
        gpu.parse_args([*inputs, "--timings", "--steps", "39"])
    # Loss is measured separately: never double-count it, or sum stage medians.
    rows = [(4, 1, 2, 0.5), (1, 4, 2, 0.5), (1, 1, 5, 0.5)]
    assert gpu.timing_summary(rows) == {"copy_and_graph": 1, "gradient_reduce": 1,
                                        "clip_and_adamw": 2, "step": 7, "isolated_loss": 0.5}


def test_split_backward_matches_full_gradient_and_waits(monkeypatch):
    torch = pytest.importorskip("torch")
    from mindseed import train

    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    import bench_8gpu as gpu

    model = train.Decoder((16, 2, 2, 32, 32, 8), 32)
    params = list(model.parameters())
    flat = torch.empty(sum(p.numel() for p in params))
    for p, buf in zip(params, flat.split([p.numel() for p in params]), strict=True):
        p.grad = buf.view_as(p)
    split = gpu.SplitBackward(model, flat)

    def check_batch(offset):
        ids = torch.arange(offset, offset+8).reshape(1, 8)
        flat.zero_()
        model(ids).square().mean().backward()
        expected = flat.clone()
        flat.zero_()
        with split.boundary.register_forward_hook(split.detach):
            model(ids).square().mean().backward()
        assert torch.count_nonzero(split.lower) == 0
        upper = split.upper.clone()
        order = []

        class Pending:
            def wait(self):
                assert torch.equal(split.upper, upper)
                assert torch.count_nonzero(split.lower) > 0
                order.append("wait")

        def reduce(buf, async_op=False):
            if async_op:
                assert buf is split.upper and torch.count_nonzero(split.lower) == 0
                order.append("upper")
                return Pending()
            assert buf is split.lower
            order.append("lower")

        split.reduce(reduce, split.finish, None)
        assert order == ["upper", "wait", "lower"]
        torch.testing.assert_close(flat, expected, rtol=0, atol=0)

    check_batch(0)
    check_batch(8)
    model.output.weight = model.token_embd.weight
    with pytest.raises(ValueError, match="disjoint"):
        gpu.SplitBackward(model, flat)


def test_confidential_offers_are_region_specific(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    import cc_prices

    sku = "8B300.240V.CC.AMD"
    row = {"instance_type": sku, "currency": "usd", "spot_price": "1",
           "location_prices": [{"location_code": "A", "spot_price": "49.45"},
                               {"location_code": "B", "spot_price": "46.48"}]}
    a, b = cc_prices.verda([row, {**row, "instance_type": "8B300.240V"}],
                           [{"location_code": "A", "availabilities": [sku]}])
    assert a["stock"] and not b["stock"] and a["usd_hour"] == 49.45
    quote = cc_prices.scenario(a, "ms-500m", 4_000_000_000, 0.35, 0)
    assert quote["five_min_required_mfu"] > 2
    assert quote["estimated_usd"] == pytest.approx(26.255, abs=0.001)
    tier = {"kind": "gpu", "gpuCount": 8, "tee": "Intel TDX", "resourceName": "b200-xlarge",
            "gpuType": "B200", "available": 0, "gpuAttestation": False, "pricePerHour": 126}
    offer, = cc_prices.voltage({"tiers": [tier, {**tier, "gpuCount": 1}]})
    assert not offer["stock"] and not offer["vendor_gpu_evidence"]


def test_confidential_cloud_distinguishes_stock_and_quota(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    import cc_prices

    monkeypatch.setenv("CONFIDENTIAL_AI_CLOUD_API_KEY", "test")
    item = {"id": "g1-b300.8x", "gpu": {"count": 8, "model": "b300"}, "vcpus": 64,
            "purchaseOptions": ["reservation", "spot"], "tees": ["tdx"],
            "spotPrice": {"currency": "USD", "perHour": "34.4"}, "spotAvailable": True,
            "locations": [{"id": "A", "spotAvailable": False, "tees": ["tdx"]},
                          {"id": "B", "spotAvailable": True, "tees": ["tdx"]},
                          {"id": "C", "spotAvailable": True, "tees": []}]}

    def request(url, headers):
        assert headers["Authorization"] == "Bearer test"
        if url == "https://api.cloud.confidential.ai/v1/sizes":
            return {"items": [item, {**item, "purchaseOptions": ["reservation"]},
                              {**item, "gpu": {"count": 1}}, {"gpu": None}]}
        assert url == "https://api.cloud.confidential.ai/v1/limits"
        return {"org": {"instances": {"limit": 2, "inUse": 1},
                        "spotGpus": {"limit": 8, "inUse": 1},
                        "vcpus": {"limit": 48, "inUse": 16}}}

    monkeypatch.setattr(cc_prices, "request", request)
    a, b = cc_prices.fetch("confidential")
    assert not a["stock"] and b["stock"] and b["region"] == "B"
    assert b["org_shortfall"] == {"spotGpus": 1, "vcpus": 32}
    assert b["usd_hour"] == 34.4
    item["spotPrice"]["currency"] = "EUR"
    with pytest.raises(ValueError, match="USD"):
        list(cc_prices.fetch("confidential"))


def test_single_b300_needs_compatible_image_and_scales_estimates(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    import cc_prices

    item = {"id": "g1-b300.1x", "gpu": {"count": 1, "model": "b300"}, "vcpus": 8,
            "purchaseOptions": ["spot"], "tees": ["tdx"],
            "spotPrice": {"currency": "USD", "perHour": "4.3"},
            "locations": [{"id": "A", "spotAvailable": False, "tees": ["tdx"]},
                          {"id": "B", "spotAvailable": True, "tees": ["tdx"]}]}
    images = {"items": [{"family": "confos-gpu", "status": "active", "artifacts": [
        {"tee": "tdx", "sizes": [item["id"]], "referenceManifest": {"digest": "test"}}]}]}
    limits = {"org": {name: {"limit": n, "inUse": 0}
                      for name, n in (("instances", 1), ("vcpus", 8), ("spotGpus", 1))}}

    def offers():
        return list(cc_prices.confidential({"items": [item]}, limits, single_images=images))

    a, b = offers()
    assert not a["stock"] and b["stock"] and not b["org_shortfall"]
    assert cc_prices.scenario(a, "ms-50m", 10**9, 0.35, 0)["dense_bf16_peak_pf"] == 2.25
    limits["org"]["spotGpus"]["inUse"] = 1
    assert offers()[1]["org_shortfall"] == {"spotGpus": 1}
    images["items"][0]["status"] = "retired"
    assert not offers()
    images["items"][0]["status"] = "active"
    images["items"][0]["artifacts"][0]["sizes"] = ["g1-b300.8x"]
    assert not offers()


def test_verda_uses_spot_inventory(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    import cc_prices

    monkeypatch.setenv("VERDA_CLOUD_API_ID", "test")
    monkeypatch.setenv("VERDA_CLOUD_API_SECRET", "test")
    sku = "8B300.240V.CC.AMD"

    def request(url, headers, data=None):
        if url.endswith("oauth2/token"):
            return {"access_token": "test"}
        if url.endswith("instance-types"):
            return [{"instance_type": sku, "currency": "usd",
                     "location_prices": [{"location_code": code, "spot_price": "49.45"}
                                         for code in ("A", "B")]}]
        assert url.endswith("instance-availability?is_spot=true")
        return [{"location_code": "B", "availabilities": [sku]}]

    monkeypatch.setattr(cc_prices, "request", request)
    assert [r["region"] for r in cc_prices.fetch("verda") if r["stock"]] == ["B"]


def test_shifted_windows_once_with_tail():
    np = pytest.importorskip("numpy")
    streams = {"a": np.arange(9), "b": np.arange(20, 31)}
    targets = {"a": 8, "b": 10}
    got = []
    for rows, valid in mix.batches(streams, targets, 2, 4, 1):
        for row, n in zip(rows, valid, strict=True):
            got.extend(row[1:n+1].tolist())
            assert all(row[i+1] == row[i] + 1 for i in range(n))
    assert sorted(got) == list(range(1, 9)) + list(range(21, 31))


def test_code_filter(monkeypatch):
    pytest.importorskip("fcntl")
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    import cache_smol

    row = {"text": "pass", "path": "sample.py", "repo_name": "demo",
           "blob_id": hashlib.sha1(b"pass", usedforsecurity=False).hexdigest(),
           "detected_licenses": ["MIT"], "license_type": "permissive"}
    assert cache_smol.permitted(row)
    assert not cache_smol.permitted({**row, "detected_licenses": []})
    assert not cache_smol.permitted({**row, "detected_licenses": ["MIT", "unknown"]})
    assert cache_smol.valid_code(row, ("demo", "sample.py", 4))
    assert not cache_smol.valid_code({**row, "text": "fail"}, ("demo", "sample.py", 4))
    assert not cache_smol.valid_code(row, None)


def test_memory_and_training_are_independent():
    config = sizing.estimate(32, tokens=48_000_000_000, sustained_pf=144, hourly_usd=220.16)
    large = next(r for r in config["profiles"] if r["name"] == "30b-a3b")
    assert large["fits"] and not large["trainer"] and not large["compute_not_ruled_out"]
    assert large["projected_seconds"] == 6000
    assert large["projected_compute_usd"] == pytest.approx(366.9333)
    assert config["required_tokens_s"] == 160_000_000
    assert sizing.estimate(32, 4)["largest_sparse_candidate"] != "30b-a3b"
    assert sizing.estimate(8)["largest_dense_candidate"] == "1b"
    assert sizing.estimate(32, bandwidth=5)["largest_sparse_candidate"] is None
    with pytest.raises(ValueError):
        sizing.estimate(0)
    with pytest.raises(ValueError):
        sizing.estimate(16, overhead=300)
