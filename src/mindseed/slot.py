# SPDX-License-Identifier: Apache-2.0
"""Owner's client for a single public-data training slot. Connect via an IAP tunnel."""

import argparse
import http.client
import json
import math
import os
import re
import secrets
import ssl
import sys
import time

import jwt
from nacl.exceptions import CryptoError
from nacl.public import PrivateKey, SealedBox

from . import attest, dataset, local, pack

MS_734K_ROOT = "d716188b50654151ed2edcb953f727771cf6939c33d20c55b3b25592eff6042c"
MAX_RESULT = 32 * 1024 * 1024
TRAIN_SECONDS = 180


def result_limit(data):
    return 144 * 1024**2 if data == dataset.EDUCATION_124 else MAX_RESULT


def train_limit(data):
    return 235 if data == dataset.EDUCATION_124 else TRAIN_SECONDS


def recipe(device, seed, data=None, *, steps=None):
    if data in (dataset.EDUCATION, dataset.EDUCATION_124):
        large = data == dataset.EDUCATION_124
        maximum = dataset.STEPS_124 if large else dataset.MAX_STEPS
        steps = maximum if steps is None else steps
        if type(steps) is not int or not 8 <= steps <= maximum:
            raise ValueError("invalid number of completed updates")
        profile = "ms-124m" if large else "ms-24m"
        plan = local.plan({"root": data.hex()}, None, profile=profile, steps=steps,
                          batch=dataset.ROWS, accum=1, seed=seed, quant="Q8_0", device=device,
                          every=4)
        plan.update(recipe=profile + "-education-v1", vocab=dataset.VOCAB)
        if large:
            plan.update(heldout=dataset.HELDOUT, loop_seconds=dataset.LOOP_124)
        return plan
    if data is not None:
        _, _, size = dataset.parse(data)
        batch = 4 if size < 65536 else 64
        # Byte fallback needs at most one token per byte plus chunk boundaries.
        steps = max(160, math.ceil((size + 4 * math.ceil(size / 8192)) / (batch * 128)))
        plan = local.plan({"root": pack.digest(data)}, None, profile="ms-734k", steps=steps,
                          batch=batch, accum=1, seed=seed, quant="Q8_0", device=device, every=4)
        plan["recipe"] = "ms-734k-text-v1"
        return plan
    plan = local.plan({"root": MS_734K_ROOT}, None, profile="ms-734k", steps=160, batch=4,
                      accum=1, seed=seed, quant="Q8_0", device=device, every=4)
    plan["recipe"] = "ms-734k-direct-q8-v1"
    return plan


def validate_124(plan, metrics):
    scores = metrics.get("heldout")
    if (not isinstance(scores, dict) or set(scores) != set(dataset.SOURCES)
            or metrics.get("parameters") != 124276992
            or metrics.get("completed_steps") != plan["steps"]
            or metrics.get("trained_tokens") != plan["tokens"]):
        raise ValueError("incomplete 124M receipt")
    for row in scores.values():
        if (not isinstance(row, dict) or row.get("targets") != dataset.EVAL_ROWS * dataset.CONTEXT
                or not all(type(row.get(k)) in (int, float) and 0 < row[k] < 100
                           for k in ("before", "after"))):
            raise ValueError("invalid held-out score")


def save(payload, device, data=None):
    line, _, weights = payload.partition(b"\n")
    if len(line) > 16384 or not weights.startswith(b"GGUF"):
        raise ValueError("invalid result envelope")
    receipt = json.loads(line)
    plan = receipt["plan"]
    metrics = receipt["metrics"]
    if (plan != recipe(device, plan["seed"], data, steps=plan.get("steps"))
            or receipt["sha256"] != pack.digest(weights)
            or metrics["gguf_bytes"] != len(weights)
            or not math.isfinite(metrics["initial_loss"])
            or not 0 < metrics["final_loss"] < metrics["initial_loss"]):
        raise ValueError("wrong recipe, corrupt GGUF or no loss improvement")
    if data == dataset.EDUCATION_124:
        validate_124(plan, metrics)
    build_id = local.key(plan)
    cache = local.cache_dir()
    lock = cache / (build_id + ".building")
    lock.mkdir(mode=0o700)
    try:
        if local.cached(cache, build_id):
            raise ValueError("duplicate result")
        path = cache / (build_id + ".gguf")
        pack.atomic(path, weights)
        pack.atomic(path.with_suffix(".json"), line + b"\n")
    finally:
        lock.rmdir()
    return {"build_id": build_id, "path": str(path), **receipt}


def post(conn, path, public, limit, key=None, *, transfer=None):
    headers = {"Content-Type": "application/octet-stream"}
    if key is not None:
        headers["Authorization"] = "Bearer " + key
    conn.request("POST", path, public, headers)
    response = conn.getresponse()
    headers_at = time.monotonic()
    if response.status == 200:
        length = response.length
        if response.chunked or length is None or not 1 <= length <= limit:
            raise ValueError(f"{path}: missing or invalid result length")
        # read(n) accepts an early EOF. Bound the declared length first, then
        # use the full-body read so truncated ciphertext never reaches libsodium.
        try:
            body = response.read()
        except http.client.IncompleteRead as exc:
            raise ValueError(f"{path}: truncated result ({len(exc.partial)}/{length})") from exc
        body_at = time.monotonic()
        if path == "/v1/train" and response.getheader("X-Mindseed-SHA256") != pack.digest(body):
            raise ValueError("encrypted response digest mismatch")
        if transfer is not None:
            transfer.update(ciphertext_bytes=len(body), body_seconds=round(body_at - headers_at, 6))
        return body
    body = response.read(128)
    if (path == "/v1/attest" and response.status == 503
            and re.fullmatch(rb"[a-zA-Z0-9-]{1,64}", body)):
        raise ValueError("attestation failed: " + body.decode("ascii"))
    raise ValueError(f"{path}: HTTP {response.status}, no usable result")


def request(port, key, *, pins=None, local_leaf=None, transport=None, data=None):
    if not pack.HEX.fullmatch(key) or (pins is None) == (local_leaf is None):
        raise ValueError("need one verified target and a 32-byte hex API key")
    started = time.monotonic()
    private = PrivateKey.generate()
    public = bytes(private.public_key)
    # Bootstrap with no secrets. Authentication is the Google-signed pin of this
    # ephemeral leaf (or the in-process rehearsal pin), not Web PKI.
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    conn = http.client.HTTPSConnection("127.0.0.1", port, context=ctx, timeout=75)
    conn.auto_open = False
    try:
        if transport is None:
            conn.connect()
        else:
            transport.settimeout(75)
            conn.sock = ctx.wrap_socket(transport)
        sock = conn.sock
        leaf = sock.getpeercert(binary_form=True)
        if pins is not None:
            nonce = attest.binding(leaf, public.hex(), pack.digest(key.encode()))
            token = post(conn, "/v1/attest", public, attest.MAX_TOKEN).decode("ascii")
            attest.verify(token, nonce=nonce, **pins)
        elif not secrets.compare_digest(leaf, local_leaf):
            raise ValueError("wrong local rehearsal certificate")
        if conn.sock is not sock:
            raise ValueError("attested connection closed before training")
        verified_at = time.monotonic()
        sock.settimeout(train_limit(data) + 15)
        transfer = {}
        encrypted = post(conn, "/v1/train", public + (data or b""), result_limit(data), key,
                         transfer=transfer)
        received_at = time.monotonic()
        result = save(SealedBox(private).decrypt(encrypted), "cuda" if pins else "cpu", data)
        result["delivery"] = {
            **transfer,
            "connection_and_verification_seconds": round(verified_at - started, 3),
            "request_through_download_seconds": round(received_at - verified_at, 3),
            "decrypt_and_save_seconds": round(time.monotonic() - received_at, 3),
        }
        # A failed acknowledgement must not discard a verified local model or
        # prompt a second training request. The operator also tears down the VM.
        try:
            sock.settimeout(5)
            ack = post(conn, "/v1/received", bytes.fromhex(pack.digest(encrypted)), 2)
            result["acknowledged"] = ack == b"ok"
        except (OSError, ValueError, http.client.HTTPException):
            result["acknowledged"] = False
    finally:
        conn.close()
    return {**result, "target": pins or "local-cpu-not-attested",
            "elapsed_seconds": round(time.monotonic() - started, 3)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("rehearse", help="one real CPU job over loopback TLS; no cloud")
    client = commands.add_parser("train", help="one job on a pinned GCP worker")
    client.add_argument("--port", type=int, default=8443)
    client.add_argument("--project", required=True)
    client.add_argument("--instance-id", required=True)
    client.add_argument("--image-sha256", required=True, help="64 hex digits, no prefix")
    args = parser.parse_args(argv)
    try:
        if args.command == "rehearse":
            import asyncio

            from .slot_worker import rehearse
            result = asyncio.run(rehearse())
        else:
            key = os.environ.get("MINDSEED_API_KEY", "")
            result = request(args.port, key, pins={
                "project": args.project, "instance": args.instance_id, "image": args.image_sha256})
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, RuntimeError, CryptoError, http.client.HTTPException,
            jwt.PyJWTError) as error:
        print("Slot failed; do not auto-retry:", error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
