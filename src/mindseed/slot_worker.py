# SPDX-License-Identifier: Apache-2.0
"""One public-data training run. The Confidential Space entry point has no flags."""

import asyncio
import contextlib
import datetime as dt
import os
import secrets
import ssl
import sys
import tempfile
import time
from pathlib import Path

import jwt
from aiohttp import web
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from nacl.public import PublicKey, SealedBox

from . import attest, dataset, local, pack, slot


def train_once(folder, device, base):
    from . import train

    if device == "cuda":
        import torch

        if torch.cuda.device_count() != 1 or "H100" not in torch.cuda.get_device_name(0):
            raise ValueError("expected exactly one H100")
    corpus = folder / "base"
    manifest = pack.pack(base, corpus, "ms-734k-v1", "Apache-2.0")
    if manifest["root"] != slot.MS_734K_ROOT:
        raise ValueError("wrong built-in training pack")
    training = (corpus, manifest)
    data = None
    if (folder / "request").exists():
        data = pack.limited(folder / "request", dataset.LIMIT + dataset.HEADER + 1)
        if data in (dataset.EDUCATION, dataset.EDUCATION_124):
            training = (Path("/opt/mindseed-mix"), None)
        else:
            pack.atomic(folder / "text" / "input.txt", dataset.materialize(data))
            dest = folder / "training"
            training = (dest, pack.pack(folder / "text", dest, "user", "private"))
    plan = slot.recipe(device, secrets.randbits(32), data)
    output = (Path("/proc/self/fd") / os.environ["MINDSEED_OUTPUT_FD"]
              if data == dataset.EDUCATION_124 and device == "cuda" else folder / "model.gguf")
    metrics = train.train(plan, training, None, output, direct_q8=True,
                          tokenizer_base=(corpus, manifest))
    if data in (dataset.EDUCATION, dataset.EDUCATION_124):
        plan = slot.recipe(device, plan["seed"], data, steps=metrics["completed_steps"])
    metrics["gguf_bytes"] = output.stat().st_size
    receipt = {"plan": plan, "metrics": metrics, "sha256": local.file_hash(output)}
    pack.atomic(folder / "receipt.json", pack.canonical(receipt))


async def compile_sealed(scratch, device, base, public, data=None):
    with tempfile.TemporaryDirectory(dir=scratch) as temp, contextlib.ExitStack() as stack:
        folder = Path(temp)
        if data is not None:
            pack.atomic(folder / "request", data)
        env = {**os.environ, "TMPDIR": temp, "HOME": temp, "CUDA_CACHE_DISABLE": "1"}
        # The 124M GGUF exceeds common /dev/shm limits. Never spill it to the boot disk.
        memory = None
        if data == dataset.EDUCATION_124 and device == "cuda":
            memory = stack.enter_context(os.fdopen(os.memfd_create("mindseed"), "w+b"))
            env["MINDSEED_OUTPUT_FD"] = str(memory.fileno())
        child = await asyncio.create_subprocess_exec(
            sys.executable, "-I", "-B", "-m", "mindseed.slot_worker", "build",
            temp, device, str(base), stdout=asyncio.subprocess.DEVNULL,
            pass_fds=(memory.fileno(),) if memory else (), env=env)
        try:
            async with asyncio.timeout(slot.train_limit(data)):
                if await child.wait() != 0:
                    raise RuntimeError("training failed")
        finally:
            if child.returncode is None:
                child.kill()
                await child.wait()
        receipt = pack.limited(folder / "receipt.json", 16384)
        limit = slot.result_limit(data) - 16384 - 64
        if memory:
            memory.seek(0)
            weights = memory.read(limit + 1)
            if not weights.startswith(b"GGUF") or len(weights) > limit:
                raise ValueError("invalid memory export")
        else:
            weights = pack.limited(folder / "model.gguf", limit)
        return SealedBox(PublicKey(public)).encrypt(receipt + b"\n" + weights)


def identity(folder):
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "mindseed-slot")])
    now = dt.datetime.now(dt.UTC)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name)
            .public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - dt.timedelta(minutes=1))
            .not_valid_after(now + dt.timedelta(minutes=20)).sign(key, hashes.SHA256()))
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    pem = folder / "identity.pem"
    enc = serialization.Encoding
    pack.atomic(pem, key.private_bytes(enc.PEM, serialization.PrivateFormat.PKCS8,
                                       serialization.NoEncryption()) + cert.public_bytes(enc.PEM))
    ctx.load_cert_chain(pem)
    pem.unlink()
    return ctx, cert.public_bytes(enc.DER)


def application(key_hash, leaf, scratch, base, device, finished):
    if not pack.HEX.fullmatch(key_hash) or device not in ("cpu", "cuda"):
        raise ValueError("invalid slot configuration")
    limit = 32 + dataset.LIMIT + dataset.HEADER + 1
    app = web.Application(client_max_size=limit + 1)
    busy = False
    challenge = None
    delivered = None
    mint = asyncio.Lock()

    async def recipient(req, maximum=32):
        if (not 32 <= (req.content_length or 0) <= maximum or req.headers.get("Content-Encoding")
                or req.content_type != "application/octet-stream" or req.query_string):
            raise web.HTTPBadRequest()
        return await req.read()

    async def evidence(req):
        nonlocal challenge
        public = await recipient(req)
        if busy or mint.locked():
            raise web.HTTPConflict()
        nonce = attest.binding(leaf, public.hex(), key_hash)
        async with mint:
            try:
                token = await asyncio.to_thread(attest.issue, nonce)
                await asyncio.to_thread(attest.verified_claims, token, nonce)
            except attest.GateError as exc:
                raise web.HTTPServiceUnavailable(text=str(exc)) from None
            except TimeoutError:
                raise web.HTTPServiceUnavailable(text="launcher-timeout") from None
            except (OSError, ValueError, jwt.PyJWTError):
                raise web.HTTPServiceUnavailable(text="launcher-io") from None
            challenge = (req.transport, public, time.monotonic() + 90)
        return web.Response(body=token.encode(), content_type="application/jwt")

    async def start(req):
        nonlocal busy, delivered
        auth = req.headers.getall("Authorization", [])
        if len(auth) != 1 or not auth[0].startswith("Bearer "):
            raise web.HTTPUnauthorized()
        key = auth[0][7:]
        if not pack.HEX.fullmatch(key) or not secrets.compare_digest(
                pack.digest(key.encode()), key_hash):
            raise web.HTTPUnauthorized()
        body = await recipient(req, limit)
        public, data = body[:32], body[32:]
        if busy:
            raise web.HTTPConflict()
        if device == "cuda" and (not challenge or challenge[0] is not req.transport
                                 or public != challenge[1] or time.monotonic() > challenge[2]):
            raise web.HTTPForbidden()
        # No await between the admission check and consuming the single slot.
        busy = True
        try:
            if data:
                if data not in (dataset.EDUCATION, dataset.EDUCATION_124):
                    dataset.parse(data)
                blob = await compile_sealed(scratch, device, base, public, data)
            else:
                blob = await compile_sealed(scratch, device, base, public)
            digest = pack.digest(blob)
            delivered = (req.transport, bytes.fromhex(digest))
            # Do not stop the guest while the TLS/IAP path still has buffered
            # ciphertext. Only a digest, not a checkpoint, is retained for ACK.
            asyncio.get_running_loop().call_later(
                120 if data == dataset.EDUCATION_124 else 45, finished.set)
            return web.Response(body=blob, headers={
                "Cache-Control": "no-store", "X-Mindseed-SHA256": digest})
        except (TimeoutError, RuntimeError, ValueError, OSError):
            finished.set()
            raise web.HTTPInternalServerError() from None

    async def received(req):
        digest = await recipient(req)
        if (delivered is None or req.transport is not delivered[0]
                or not secrets.compare_digest(delivered[1], digest)):
            raise web.HTTPForbidden()
        finished.set()
        return web.Response(body=b"ok")

    if device == "cuda":
        app.router.add_post("/v1/attest", evidence)
    app.router.add_post("/v1/train", start)
    app.router.add_post("/v1/received", received)
    return app


@contextlib.asynccontextmanager
async def serve(key_hash, scratch, device, base):
    with tempfile.TemporaryDirectory(dir=scratch) as name:
        ctx, leaf = identity(Path(name))
        finished = asyncio.Event()
        app = application(key_hash, leaf, Path(name), base, device, finished)
        runner = web.AppRunner(app, access_log=None, keepalive_timeout=60,
                               auto_decompress=False, shutdown_timeout=15)
        await runner.setup()
        try:
            address = ("127.0.0.1", 0) if device == "cpu" else ("0.0.0.0", 8443)
            await web.TCPSite(runner, *address, ssl_context=ctx).start()
            yield runner.addresses[0][1], leaf, finished
        finally:
            await runner.cleanup()


async def rehearse():
    key = secrets.token_hex(32)
    base = Path(__file__).resolve().parents[2] / "examples/base"
    async with serve(pack.digest(key.encode()), None, "cpu", base) as (port, leaf, _):
        return await asyncio.to_thread(slot.request, port, key, local_leaf=leaf)


async def cloud():
    import resource

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    scratch = Path("/dev/shm")
    if (not any(row.split()[1:3] == [str(scratch), "tmpfs"]
                for row in Path("/proc/mounts").read_text().splitlines())
            or len(Path("/proc/swaps").read_text().splitlines()) != 1):
        raise RuntimeError("requires memory-only scratch and no swap")
    async with serve(os.environ["MINDSEED_KEY_SHA256"], scratch, "cuda",
                     Path("/opt/ms-734k")) as (_, _, finished):
        await asyncio.wait_for(finished.wait(), timeout=660)


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "build":
        train_once(Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
    elif len(sys.argv) == 1:
        asyncio.run(cloud())
    else:
        raise SystemExit("unexpected arguments")
