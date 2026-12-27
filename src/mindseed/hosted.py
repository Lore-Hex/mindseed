# SPDX-License-Identifier: Apache-2.0
"""Source-only remote client. The broker sees neither the text nor the GGUF."""
import asyncio
import http.client
import json
import os
import secrets
import socket
import sys
import time

import aiohttp
from nacl.exceptions import CryptoError

from . import attest, dataset, local, pack, slot, tunnel

# Operator's private IAP forward. The local peer is untrusted until attested.
API = "https://127.0.0.1:18443"
PROJECT = "mindseed-cc-20261227"
IMAGE = "6be0d8a73bc7881e4ab9effd2727acba119c094a51c3a7e7254a4322124b07dd"
EDUCATION_IMAGE = "57fbd350a5c93bbdfb2b5d7a5517ea3d5bff81f4c38f8f6287c0e8e331a231ff"
DISPATCH_IMAGE = "1079090579dcbcc7911d5126b9fb9fa7189d19b1201ac234139f7598e2ee9c96"
DISPATCH_INSTANCE = "6996674141103071194"


async def no_redirect(*args):
    raise ValueError("refusing redirect")


async def dispatcher():
    # This first, untrusted connection gets only fresh random bytes. Pin the
    # attested leaf on a separate connector before attaching any credentials.
    if not API.startswith("https://") or not DISPATCH_IMAGE or not DISPATCH_INSTANCE:
        raise ValueError("no pinned confidential dispatcher; no ticket spent")
    challenge = secrets.token_hex(32)
    async with (aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=50),
                                      auto_decompress=False) as probe,
                probe.post(API + "/v1/dispatcher-evidence", data=challenge.encode(),
                           ssl=False, allow_redirects=False) as reply):
        if (reply.status != 200 or not reply.content_length
                or reply.content_length > attest.MAX_TOKEN + 512):
            raise ValueError("dispatcher evidence unavailable; no ticket spent")
        evidence = await reply.json()
    if not isinstance(evidence, dict) or set(evidence) != {"token", "fingerprint"}:
        raise ValueError("wrong dispatcher response; no ticket spent")
    await asyncio.to_thread(attest.verify_dispatcher, **evidence, challenge=challenge,
                            project=PROJECT, instance=DISPATCH_INSTANCE, image=DISPATCH_IMAGE)
    return aiohttp.Fingerprint(bytes.fromhex(evidence["fingerprint"]))


async def verify_api(large=False, *, pin=None):
    pin = pin or await dispatcher()
    async with (aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as session,
                session.get(API + "/v1/info", ssl=pin, allow_redirects=False) as info):
        data = await info.json() if info.status == 200 else {}
        if large:
            if data.get("education_124") != dataset.education_124_info(EDUCATION_IMAGE):
                raise ValueError("124M profile unavailable or changed; no ticket spent")
            return EDUCATION_IMAGE
        if data.get("image") != IMAGE:
            raise ValueError("API unavailable or worker changed; verify an updated launcher")
    return IMAGE


async def exchange(seed, body):
    admission = pack.digest(("admission:" + seed).encode())
    secret = pack.digest(("training:" + seed + ":" + pack.digest(body)).encode())
    headers = {"Authorization": "Bearer " + admission}
    large = body == dataset.EDUCATION_124
    if large:
        headers["X-Mindseed-Profile"] = "ms-124m"
    trace = aiohttp.TraceConfig()
    trace.on_request_redirect.append(no_redirect)
    started = time.monotonic()
    pin = await dispatcher()
    image = await verify_api(large, pin=pin)
    async with (asyncio.timeout(730 if large else 540),
                aiohttp.ClientSession(headers=headers, trace_configs=[trace],
                                      timeout=aiohttp.ClientTimeout(total=160)) as session):
        async with session.post(API + "/v1/slots", ssl=pin, data=pack.digest(secret.encode()).encode(),
                                allow_redirects=False) as response:
            if response.status != 200:
                raise ValueError(f"slot admission HTTP {response.status}; no automatic retry")
            instance = (await response.json())["instance"]
            if not isinstance(instance, str) or not instance.isdecimal():
                raise ValueError("missing instance identity")
            allocated = time.monotonic()
        print("Waiting for the confidential worker...", file=sys.stderr, flush=True)
        async with session.ws_connect(API + "/v1/slots/stream", heartbeat=25, ssl=pin,
                                      max_msg_size=tunnel.MESSAGE_LIMIT) as ws:
            if await ws.receive_json(timeout=290) != {"instance": instance}:
                raise ValueError("worker changed")
            ready = time.monotonic()
            print("Checking hardware and image before upload...", file=sys.stderr, flush=True)
            pins = {"project": PROJECT, "instance": instance, "image": image}
            client, bridge = socket.socketpair()
            with client, bridge:
                bridge.setblocking(False)
                reader, writer = await asyncio.open_connection(sock=bridge)
                transport = asyncio.create_task(tunnel.relay(ws, reader, writer))
                try:
                    result = await asyncio.to_thread(slot.request, None, secret, pins=pins,
                                                     transport=client, data=body)
                finally:
                    transport.cancel()
                    await asyncio.gather(transport, return_exceptions=True)
                    writer.close()
            result["admission_and_allocation_seconds"] = round(allocated - started, 3)
            result["boot_to_worker_seconds"] = round(ready - allocated, 3)
            result["provision_to_tls_seconds"] = round(ready - started, 3)
            result["provision_through_download_seconds"] = round(time.monotonic() - started, 3)
            return result


def read_ticket(key_file):
    if os.name == "posix" and (key_file.stat().st_mode & 0o077 or
                               key_file.stat().st_uid != os.getuid()):
        raise ValueError("use an owner-only key file on the local computer")
    seed = pack.limited(key_file, 66).decode("ascii").strip()
    if not pack.HEX.fullmatch(seed):
        raise ValueError("expected a single-use Mindseed key")
    return seed


def submit(paths, pieces, key_file, *, education=False, profile=None, dry_run=False, check_api=False):
    if check_api and not dry_run:
        raise ValueError("--check-api requires --dry-run")
    if education and (paths or pieces):
        raise ValueError("use either --education or text inputs, never both")
    if profile is not None and (not education or profile not in ("ms-24m", "ms-124m")):
        raise ValueError("select --education with --profile ms-24m or ms-124m")
    if not key_file and not dry_run:
        raise ValueError("training requires --key-file; use --dry-run to preview")
    large = profile == "ms-124m"
    selector = dataset.EDUCATION_124 if large else dataset.EDUCATION
    body = selector if education else dataset.inputs(paths, pieces)
    seed = read_ticket(key_file) if key_file else None
    path = None
    if seed:
        cache = local.cache_dir()
        pointer = cache / ("slot-" + pack.digest(("cache:" + seed).encode()) + ".json")
    if seed and pointer.exists():
        previous = json.loads(pack.limited(pointer, 512))
        if previous["data"] != pack.digest(body):
            raise ValueError("this key already trained on a different input")
        path = local.cached(cache, previous["build_id"])
        if not path:
            raise ValueError("local result missing; this key is spent")
    try:
        if dry_run:
            plan = slot.recipe("cuda", 0, body)
            return {"dry_run": True, "profile": plan["profile"], "max_targets": plan["tokens"],
                    "selection_bytes": len(body), "selection_sha256": pack.digest(body),
                    "local_text_bytes": 0 if education else len(dataset.parse(body)[1]),
                    "cache_hit": bool(path) if seed else None, "ticket_read": bool(seed),
                    "max_vm_seconds": dataset.VM_SECONDS_124 if large else 360,
                    "checked_image": asyncio.run(verify_api(large)) if check_api else None}
        if path:
            return {"cache_hit": True, "path": str(path), "build_id": path.stem}
        result = asyncio.run(exchange(seed, body))
    except (aiohttp.ClientError, http.client.HTTPException, OSError, CryptoError) as exc:
        raise ValueError(f"slot failed ({type(exc).__name__}); check status before retry") from None
    pack.atomic(pointer, pack.canonical({"data": pack.digest(body), "build_id": result["build_id"]}))
    return result
