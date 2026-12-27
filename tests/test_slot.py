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

from mindseed import attest, gcp, local, pack, slot, slot_worker

KEY = "ab" * 32
PINS = {"image": "b" * 64, "instance": "123", "project": "mindseed-test"}


@pytest.fixture
def signed(monkeypatch):
    signer = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    monkeypatch.setattr(attest, "google_key", lambda _: signer.public_key())

    def issue(nonce, field=None, value=None):
        now = int(time.time())
        claims = {
            "aud": attest.AUDIENCE, "iss": attest.ISSUER, "iat": now, "exp": now + 300,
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
        if field:
            obj = claims
            *keys, last = field.split(".")
            for key in keys:
                obj = obj[key]
            obj[last] = value
        return jwt.encode(claims, signer, algorithm="RS256")

    return issue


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
