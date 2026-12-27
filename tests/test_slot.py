# SPDX-License-Identifier: Apache-2.0
import asyncio
import http.client
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("aiohttp")
jwt = pytest.importorskip("jwt")
from aiohttp import web
from cryptography.hazmat.primitives.asymmetric import rsa
from nacl.public import PublicKey, SealedBox

from mindseed import api, attest, dataset, gcp, hosted, local, pack, slot, slot_worker

KEY = "ab" * 32
PINS = {"image": "b" * 64, "instance": "123", "project": "mindseed-test"}


@pytest.fixture
def signed(monkeypatch):
    signer = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    monkeypatch.setattr(attest, "google_key", lambda _: signer.public_key())

    def issue(nonce, field=None, value=None, *, audience=attest.AUDIENCE):
        now = int(time.time())
        claims = {
            "aud": audience, "iss": attest.ISSUER, "iat": now, "exp": now + 300,
            "hwmodel": "GCP_INTEL_TDX", "eat_nonce": [nonce], "swname": "CONFIDENTIAL_SPACE",
            "secboot": True, "dbgstat": "disabled-since-boot",
            "submods": {
                "confidential_space": {"support_attributes": ["STABLE"]},
                "container": {"image_digest": "sha256:" + PINS["image"]},
                "gce": {"project_id": PINS["project"], "instance_id": PINS["instance"]},
                "nvidia_gpu": {"cc_feature": "SPT", "cc_mode": "ON",
                               "gpus": [{"hwmodel": "GCP_NVIDIA_H100"}]},
            },
        }
        if audience == attest.DISPATCH_AUDIENCE:
            del claims["submods"]["nvidia_gpu"]
            claims["submods"]["container"]["image_digest"] = "sha256:" + "d" * 64
        if field:
            obj = claims
            *keys, last = field.split(".")
            for key in keys:
                obj = obj[key]
            obj[last] = value
        return jwt.encode(claims, signer, algorithm="RS256")

    return issue


def test_dispatcher_is_distinct_from_gpu(signed):
    challenge, leaf = "a" * 64, "c" * 64
    nonce = attest.dispatch_binding(challenge, leaf)
    token = signed(nonce, audience=attest.DISPATCH_AUDIENCE)
    kw = {**PINS, "image": "d" * 64, "challenge": challenge, "fingerprint": leaf}
    attest.verify_dispatcher(token, **kw)
    for field in kw:
        with pytest.raises(attest.GateError):
            attest.verify_dispatcher(token, **{**kw, field: "9" * 64})
    with pytest.raises(attest.GateError):
        attest.verify_dispatcher(signed(nonce), **{**kw, "image": PINS["image"]})
    with pytest.raises(attest.GateError):
        attest.verified_claims(token, nonce)
    with pytest.raises(attest.GateError):
        attest.verify_dispatcher(signed(nonce, "dbgstat", "enabled",
                                        audience=attest.DISPATCH_AUDIENCE), **kw)


@pytest.mark.parametrize(("field", "value"), [
    ("secboot", False), ("hwmodel", "GCE"), ("dbgstat", "enabled"), ("eat_nonce", ["0" * 64]),
    ("iss", "other"), ("aud", "other"), ("exp", 0), ("iat", 1),
    ("submods.nvidia_gpu.cc_mode", "DEVTOOLS"), ("submods.nvidia_gpu.cc_mode", "OFF"),
    ("submods.nvidia_gpu.gpus", []), ("submods.nvidia_gpu.gpus", [{"hwmodel": "other"}]),
    ("submods.confidential_space.support_attributes", ["EXPERIMENTAL"]),
    ("submods.gce.instance_id", "124"), ("submods.gce.project_id", "another-project"),
    ("submods.container.image_digest", "sha256:" + "0" * 64),
])
def test_attestation_pins(signed, field, value):
    nonce = attest.binding(b"leaf", "1" * 64, pack.digest(KEY.encode()))
    with pytest.raises((ValueError, jwt.PyJWTError)):
        attest.verify(signed(nonce, field, value), nonce=nonce, **PINS)


def test_clock_wait_never_accepts_early_or_refetches(signed, monkeypatch):
    nonce = "9" * 64
    lookup = Mock(wraps=attest.google_key)
    monkeypatch.setattr(attest, "google_key", lookup)
    nbf = int(time.time()) + 1
    token = signed(nonce, "nbf", nbf)
    attest.verify(token, nonce=nonce, **PINS)
    assert time.time() >= nbf
    lookup.assert_called_once_with(token)
    monkeypatch.setattr(attest, "time", SimpleNamespace(monotonic=Mock(side_effect=[0, 21])))
    with pytest.raises(attest.GateError, match="clock-not-valid"):
        attest.verify(signed(nonce, "nbf", nbf + 300), nonce=nonce, **PINS)


def test_launch_is_private_and_bounded():
    args = gcp.launch_args(PINS["project"], "us-east5-a", PINS["image"],
                           "mindseed-" + "1" * 24, pack.digest(KEY.encode()))
    assert KEY not in str(args)
    assert {"--provisioning-model=SPOT", "--confidential-compute-type=TDX",
            "--machine-type=a3-highgpu-1g", "--no-address", "--shielded-secure-boot",
            "--max-run-duration=10m", "--instance-termination-action=DELETE"} <= set(args)
    assert "tee-install-gpu-driver=true" in str(args)
    assert "@sha256:" + PINS["image"] in str(args)


def test_failure_requests_delete_without_retry(monkeypatch):
    monkeypatch.setenv("MINDSEED_API_KEY", KEY)
    tunnel = Mock()
    delete = Mock()
    attempt = Mock(side_effect=TimeoutError("unknown status"))
    created = []

    def create(cmd, timeout):
        assert "MINDSEED_API_KEY" not in os.environ and KEY not in str(cmd)
        created.append(cmd[4])
        return json.dumps([{"id": "998", "name": cmd[4]}])

    monkeypatch.setattr(gcp.subprocess, "check_output", create)
    monkeypatch.setattr(gcp.subprocess, "run", delete)
    monkeypatch.setattr(gcp.subprocess, "Popen", Mock(return_value=tunnel))
    monkeypatch.setattr(gcp, "wait_for_worker", Mock())
    monkeypatch.setattr(slot, "request", attempt)
    args = SimpleNamespace(launch_one_spot=True, project=PINS["project"], minutes=6,
                           image_sha256=PINS["image"], zone="us-east5-a", port=18443)
    with pytest.raises(TimeoutError):
        gcp.once(args)
    assert len(created) == 1
    attempt.assert_called_once_with(18443, KEY, pins={**PINS, "instance": "998"})
    tunnel.terminate.assert_called_once()
    delete.assert_called_once()
    assert delete.call_args.args[0][3:5] == ["delete", created[0]]


def test_profile_names_and_legacy_aliases():
    for old, new in [("demo", "ms-734k"), ("124m", "ms-124m"), ("500m", "ms-500m")]:
        opts = {"steps": 2, "batch": 1, "accum": 1, "seed": 42,
                "quant": "Q8_0", "device": "cpu", "every": 4}
        base = {"root": slot.MS_734K_ROOT}
        assert local.plan(base, None, profile=old, **opts) == local.plan(
            base, None, profile=new, **opts)


def test_attested_protocol_on_loopback(tmp_path, signed, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(attest, "issue", signed)
    runs = []

    async def fake_train(scratch, device, base, public):
        runs.append(device)
        weights = b"GGUFtest"
        receipt = {"plan": slot.recipe(device, 123), "sha256": pack.digest(weights), "metrics": {
            "gguf_bytes": len(weights), "initial_loss": 3, "final_loss": 2}}
        return SealedBox(PublicKey(public)).encrypt(pack.canonical(receipt) + b"\n" + weights)

    monkeypatch.setattr(slot_worker, "compile_sealed", fake_train)

    async def exercise():
        ctx, leaf = slot_worker.identity(tmp_path)
        finished = asyncio.Event()
        app = slot_worker.application(pack.digest(KEY.encode()), leaf, tmp_path, tmp_path,
                                      "cuda", finished)
        real_save = slot.save

        def check_save(*args):
            assert not finished.is_set()
            return real_save(*args)

        monkeypatch.setattr(slot, "save", check_save)
        runner = web.AppRunner(app, auto_decompress=False)
        await runner.setup()
        try:
            await web.TCPSite(runner, "127.0.0.1", 0, ssl_context=ctx).start()
            port = runner.addresses[0][1]
            monkeypatch.setattr(attest, "issue", lambda n: signed(
                n, "submods.nvidia_gpu.cc_mode", "DEVTOOLS"))
            with pytest.raises(ValueError, match="attestation failed: gpu-cc-on"):
                await asyncio.to_thread(slot.request, port, KEY, pins=PINS)
            monkeypatch.setattr(attest, "issue", signed)
            with pytest.raises(ValueError, match="wrong image"):
                await asyncio.to_thread(slot.request, port, KEY, pins={**PINS, "image": "1"*64})
            with pytest.raises(ValueError, match="evidence"):
                await asyncio.to_thread(slot.request, port, "1"*64, pins=PINS)
            # The local pin route cannot authorize a cloud worker without evidence.
            with pytest.raises(ValueError, match="403"):
                await asyncio.to_thread(slot.request, port, KEY, local_leaf=leaf)
            with pytest.raises(ValueError, match="401"):
                await asyncio.to_thread(slot.request, port, "1"*64, local_leaf=leaf)
            assert not runs
            result = await asyncio.to_thread(slot.request, port, KEY, pins=PINS)
            assert result["acknowledged"] and finished.is_set()
            assert result["delivery"]["ciphertext_bytes"] > result["metrics"]["gguf_bytes"]
            assert result["delivery"]["body_seconds"] >= 0
            assert local.cached(local.cache_dir(), result["build_id"]).read_bytes() == b"GGUFtest"
            with pytest.raises(ValueError, match="409"):
                await asyncio.to_thread(slot.request, port, KEY, pins=PINS)
            assert runs == ["cuda"]
        finally:
            await runner.cleanup()

    asyncio.run(exercise())


def test_truncated_response_is_not_a_decryption_failure():
    conn = Mock()
    response = conn.getresponse.return_value
    response.status, response.length, response.chunked = 200, 100, False
    response.read.side_effect = http.client.IncompleteRead(b"x" * 40, 60)
    with pytest.raises(ValueError, match="truncated result .40/100"):
        slot.post(conn, "/v1/train", bytes(32), 100)
    response.read.assert_called_once_with()
    response.read.side_effect = None
    response.read.return_value = b"x" * 100
    response.getheader.return_value = "0" * 64
    with pytest.raises(ValueError, match="digest mismatch"):
        slot.post(conn, "/v1/train", bytes(32), 100)


@pytest.mark.skipif(not os.getenv("MINDSEED_LLAMA_DIR"), reason="requires installed trainer")
def test_cpu_round_trip(tmp_path, monkeypatch, capfd):
    monkeypatch.setenv("HOME", str(tmp_path))
    result = asyncio.run(slot_worker.rehearse())
    assert result["target"] == "local-cpu-not-attested"
    assert result["acknowledged"]
    path = local.cached(local.cache_dir(), result["build_id"])
    assert path.stat().st_mode & 0o077 == 0
    local.run(path, Path(os.environ["MINDSEED_LLAMA_DIR"]), "The signal word at Copper Cove is", 5)
    assert "lantern" in capfd.readouterr().out


def test_text_inputs_and_receipt(tmp_path):
    text = tmp_path / "prompt.jsonl"
    text.write_text('{"prompt":"hello"}')
    body = dataset.inputs([text], [])
    assert dataset.materialize(body) == text.read_bytes()
    for bad in (b'[]\n', b'[]\n\x00', b'[]\n\xff', b'[[1,2,3]]\na'):
        with pytest.raises(ValueError):
            dataset.parse(bad)
    for bad in ("python-edu:25:9", "unknown:0:20", "cosmopedia-v2:0:4194305"):
        with pytest.raises(ValueError):
            dataset.inputs([], [bad])
    receipt = {"plan": slot.recipe("cuda", 5, body), "metrics": {}}
    with pytest.raises(ValueError, match="wrong recipe"):
        slot.save(pack.canonical(receipt) + b"\nGGUF", "cuda", body + b"changed")


def test_provider_pins():
    vm = api.instance(PINS["project"], PINS["image"], "test", "1"*64)
    assert vm["scheduling"]["maxRunDuration"]["seconds"] == "360"
    assert vm["scheduling"]["provisioningModel"] == "SPOT"
    assert vm["scheduling"]["instanceTerminationAction"] == "DELETE"
    assert vm["disks"][0]["autoDelete"]
    assert "accessConfigs" not in vm["networkInterfaces"][0]
    assert vm["confidentialInstanceConfig"]["confidentialInstanceType"] == "TDX"


def test_single_admission(monkeypatch):
    from unittest.mock import AsyncMock

    cloud = api.Cloud(None, PINS["project"], PINS["image"])
    call = AsyncMock(return_value=None)
    monkeypatch.setattr(cloud, "call", call)
    with pytest.raises(web.HTTPGone):
        asyncio.run(cloud.create("a"*64, "test", "b"*64))
    assert call.await_count == 1
    assert call.call_args.kwargs["params"]["ifGenerationMatch"] == "0"


@pytest.mark.parametrize("large", [False, True])
def test_entire_tunnel(tmp_path, signed, monkeypatch, large):
    from aiohttp.test_utils import TestServer

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(attest, "issue", signed)
    monkeypatch.setattr(hosted, "EDUCATION_IMAGE" if large else "IMAGE", PINS["image"])
    monkeypatch.setattr(hosted, "PROJECT", PINS["project"])
    monkeypatch.setattr(hosted, "DISPATCH_IMAGE", "d" * 64)
    monkeypatch.setattr(hosted, "DISPATCH_INSTANCE", PINS["instance"])
    body = (dataset.EDUCATION_124 if large else
            dataset.inputs([], ["python-edu:4:1024"]) + b"a" * (3 * 1024**2))
    size = 132718528 if large else 25934880
    secret = pack.digest(("training:" + KEY + ":" + pack.digest(body)).encode())
    key_hash = pack.digest(secret.encode())
    admission = pack.digest(("admission:" + KEY).encode())
    grant = pack.digest(admission.encode())

    async def fake_train(scratch, device, base, public, data):
        assert data == body
        weights = b"GGUF" + bytes(size - 4)
        receipt = {"plan": slot.recipe(device, 123, data), "sha256": pack.digest(weights),
                   "metrics": {"gguf_bytes": len(weights), "initial_loss": 3, "final_loss": 2}}
        if large:
            receipt["metrics"].update(parameters=124276992, completed_steps=dataset.STEPS_124,
                                      trained_tokens=receipt["plan"]["tokens"], heldout={
                                          n: {"targets": 8192, "before": 10, "after": 5}
                                          for n in dataset.SOURCES})
        return SealedBox(PublicKey(public)).encrypt(pack.canonical(receipt) + b"\n" + weights)

    monkeypatch.setattr(slot_worker, "compile_sealed", fake_train)

    async def exercise():
        ctx, leaf = slot_worker.identity(tmp_path)
        done = asyncio.Event()
        app = slot_worker.application(key_hash, leaf, tmp_path, tmp_path, "cuda", done)
        runner = web.AppRunner(app)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", 0, ssl_context=ctx).start()

        class FakeCloud:
            current = None
            calls = 0
            image = hosted.IMAGE

            async def lookup(self, name):
                return self.current

            async def create(self, token, name, digest, *, education_image=None):
                assert token == grant and digest == key_hash
                assert education_image == (PINS["image"] if large else None)
                self.calls += 1
                self.current = dict(api.instance(PINS["project"], PINS["image"], name, digest,
                                                 large=large),
                                    status="RUNNING", id="123")
                duration = self.current["scheduling"]["maxRunDuration"]["seconds"]
                assert duration == ("600" if large else "360")

            async def connect(self, vm):
                return await asyncio.open_connection(*runner.addresses[0])

            async def delete(self, name):
                self.current = None

        cloud = FakeCloud()
        try:
            broker_tls, broker_leaf = slot_worker.identity(tmp_path)
            app = api.application(cloud, ["e"*64] if large else [grant], leaf=broker_leaf,
                                  education_image=hosted.EDUCATION_IMAGE,
                                  education_grants=[grant] if large else [])
            server = TestServer(app)
            await server.start_server(ssl=broker_tls)
            try:
                monkeypatch.setattr(hosted, "API", str(server.make_url("")).rstrip("/"))
                with pytest.raises(ValueError, match="401"):
                    await hosted.exchange("c"*64, body)
                with pytest.raises(ValueError, match="401"):
                    await hosted.exchange(KEY, dataset.EDUCATION if large else dataset.EDUCATION_124)
                assert not cloud.calls
                result = await hosted.exchange(KEY, body)
                assert result["acknowledged"] and done.is_set() and cloud.calls == 1
                assert Path(result["path"]).stat().st_size == size
            finally:
                await server.close()
        finally:
            await runner.cleanup()

    asyncio.run(exercise())


@pytest.mark.skipif(not os.getenv("MINDSEED_LLAMA_DIR"), reason="requires installed trainer")
def test_custom_training(tmp_path, monkeypatch, capfd):
    monkeypatch.setenv("HOME", str(tmp_path))
    content = b"[]\n" + b"The signal word at Stone Isle is candle.\n" * 32

    async def exercise():
        base = Path(__file__).resolve().parents[1] / "examples/base"
        async with slot_worker.serve(pack.digest(KEY.encode()), None, "cpu", base) as (p, leaf, _):
            return await asyncio.to_thread(slot.request, p, KEY, local_leaf=leaf, data=content)

    result = asyncio.run(exercise())
    assert result["acknowledged"] and result["plan"]["base"] == pack.digest(content)
    path = local.cached(local.cache_dir(), result["build_id"])
    local.run(path, Path(os.environ["MINDSEED_LLAMA_DIR"]), "The signal word at Stone Isle is", 6)
    assert "candle" in capfd.readouterr().out


def test_education_limit_and_actual_tokens(tmp_path):
    with pytest.raises(ValueError, match="either"):
        hosted.submit([tmp_path], [], tmp_path, education=True)
    bound = slot.recipe("cuda", 7, dataset.EDUCATION)
    assert bound["tokens"] == 33554432 and bound["profile"] == "ms-24m"
    stopped = slot.recipe("cuda", 7, dataset.EDUCATION, steps=100)
    assert stopped["tokens"] == 1638400 and stopped["base"] == dataset.WINDOWS
    for n in (0, 7, 2049):
        with pytest.raises(ValueError):
            slot.recipe("cuda", 7, dataset.EDUCATION, steps=n)


def test_124_profile_limits_and_validation():
    with pytest.raises(ValueError, match="--education"):
        hosted.submit([], [], None, dry_run=True, profile="ms-124m")
    preview = hosted.submit([], [], None, dry_run=True, education=True, profile="ms-124m")
    assert preview["max_targets"] == 134217728 and preview["max_vm_seconds"] == 600
    assert preview["selection_bytes"] == 32 and not preview["ticket_read"]
    with pytest.raises(ValueError, match="dedicated tickets"):
        api.application(SimpleNamespace(image=hosted.IMAGE), ["a"*64],
                        education_image=hosted.EDUCATION_IMAGE, education_grants=["a"*64])
    for n in (7, 8193, 8.0):
        with pytest.raises(ValueError):
            slot.recipe("cuda", 7, dataset.EDUCATION_124, steps=n)
    plan = slot.recipe("cuda", 7, dataset.EDUCATION_124, steps=100)
    assert plan["tokens"] == 1638400 and plan["base"] == dataset.WINDOWS_124
    assert plan["heldout"] == dataset.HELDOUT
    scores = {n: {"before": 10, "after": 5, "targets": 8192} for n in dataset.SOURCES}
    metrics = {"parameters": 124276992, "completed_steps": 100, "trained_tokens": 1638400,
               "heldout": scores}
    slot.validate_124(plan, metrics)
    for change in ({"completed_steps": 101}, {"trained_tokens": 0}, {"heldout": {}}):
        with pytest.raises(ValueError):
            slot.validate_124(plan, {**metrics, **change})
    scores["python-edu"]["after"] = float("nan")
    with pytest.raises(ValueError, match="held-out"):
        slot.validate_124(plan, metrics)


def test_offline_redemption_checks_cache_and_inputs(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    ticket = tmp_path / "ticket"
    pack.atomic(ticket, KEY.encode())
    text = tmp_path / "demo.txt"
    text.write_text("local only")
    calls = []

    async def once(seed, data):
        assert seed == KEY
        calls.append(data)
        weights = b"GGUFtest"
        receipt = {"plan": slot.recipe("cuda", 1, data), "sha256": pack.digest(weights),
                   "metrics": {"gguf_bytes": len(weights), "initial_loss": 2, "final_loss": 1}}
        return slot.save(pack.canonical(receipt) + b"\n" + weights, "cuda", data)

    monkeypatch.setattr(hosted, "exchange", once)
    assert not hosted.submit([text], [], ticket, dry_run=True)["cache_hit"]
    assert not calls
    result = hosted.submit([text], [], ticket)
    assert hosted.submit([text], [], ticket, dry_run=True)["cache_hit"]
    assert hosted.submit([text], [], ticket)["cache_hit"]
    Path(result["path"]).write_bytes(b"bad")
    with pytest.raises(ValueError, match="cache integrity"):
        hosted.submit([text], [], ticket)
    text.write_text("different")
    with pytest.raises(ValueError, match="different input"):
        hosted.submit([text], [], ticket)
    assert len(calls) == 1


def test_preview_never_redeems(monkeypatch, tmp_path, signed):
    from aiohttp.test_utils import TestServer

    def fail(*args, **kwargs):
        pytest.fail("offline preview made a network request")

    with monkeypatch.context() as ctx:
        ctx.setattr(hosted.aiohttp, "ClientSession", fail)
        preview = hosted.submit([], [], None, dry_run=True, education=True)
        assert preview["max_targets"] == 33554432 and preview["selection_bytes"] == 32
        assert not preview["ticket_read"] and preview["cache_hit"] is None
        with pytest.raises(ValueError, match="dry-run"):
            hosted.submit([], [], None, education=True, check_api=True)

    async def exercise():
        calls = []

        async def info(req):
            calls.append((req.method, req.path, req.headers.get("Authorization")))
            if req.path == "/v1/dispatcher-evidence":
                # Valid signature for a different TLS endpoint must not admit a request.
                fingerprint = "f" * 64
                nonce = attest.dispatch_binding(await req.text(), fingerprint)
                return web.json_response({"token": signed(nonce, audience=attest.DISPATCH_AUDIENCE),
                                          "fingerprint": fingerprint})
            return web.json_response({"image": "0"*64})

        app = web.Application()
        app.router.add_route("*", "/{path:.*}", info)
        ctx, _ = slot_worker.identity(tmp_path)
        monkeypatch.setattr(hosted, "DISPATCH_IMAGE", "d" * 64)
        monkeypatch.setattr(hosted, "DISPATCH_INSTANCE", PINS["instance"])
        monkeypatch.setattr(hosted, "PROJECT", PINS["project"])
        server = TestServer(app)
        await server.start_server(ssl=ctx)
        try:
            monkeypatch.setattr(hosted, "API", str(server.make_url("")).rstrip("/"))
            with pytest.raises(hosted.aiohttp.ServerFingerprintMismatch):
                await hosted.verify_api()
            with pytest.raises(hosted.aiohttp.ServerFingerprintMismatch):
                await hosted.exchange(KEY, dataset.EDUCATION_124)
        finally:
            await server.close()
        assert calls == [("POST", "/v1/dispatcher-evidence", None)] * 2

    asyncio.run(exercise())


def test_piece_verified_before_use(tmp_path, monkeypatch):
    source = tmp_path / "src"
    source.mkdir()
    (source / "test.txt").write_text('{"text":"example sentence"}\n')
    store = tmp_path / "pack"
    m = pack.pack(source, store, "synthetic", "Apache-2.0")
    pack.atomic(store / "manifests" / (m["root"] + ".json"), pack.manifest_bytes(m))
    monkeypatch.setitem(dataset.SOURCES, "test", (m["root"], 1))
    body = dataset.inputs([], ["test:0:8"])
    assert dataset.materialize(body, store) == b"example "
    next((store / "chunks").iterdir()).write_bytes(pack.zstd.compress(b"x"*27))
    with pytest.raises(ValueError):
        dataset.materialize(body, store)
