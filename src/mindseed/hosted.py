# SPDX-License-Identifier: Apache-2.0
"""Source-only remote client. The broker sees neither the text nor the GGUF."""
import asyncio
import http.client
import json
import os
import socket
import sys
import time

import aiohttp
from nacl.exceptions import CryptoError

from . import dataset, local, pack, slot, tunnel

API = "https://mindseed-api-896357133960.us-east5.run.app"
PROJECT = "mindseed-cc-20261227"
IMAGE = "6be0d8a73bc7881e4ab9effd2727acba119c094a51c3a7e7254a4322124b07dd"


async def no_redirect(*args):
    raise ValueError("refusing redirect")


async def exchange(seed, body):
    admission = pack.digest(("admission:" + seed).encode())
    secret = pack.digest(("training:" + seed + ":" + pack.digest(body)).encode())
    headers = {"Authorization": "Bearer " + admission}
    trace = aiohttp.TraceConfig()
    trace.on_request_redirect.append(no_redirect)
    started = time.monotonic()
    async with (asyncio.timeout(540),
                aiohttp.ClientSession(headers=headers, trace_configs=[trace],
                                      timeout=aiohttp.ClientTimeout(total=160)) as session):
        # Avoid consuming a ticket when an old USB pins an obsolete worker.
        async with session.get(API + "/v1/info", allow_redirects=False) as info:
            if info.status != 200 or (await info.json()).get("image") != IMAGE:
                raise ValueError("API unavailable or worker changed; verify an updated launcher")
        async with session.post(API + "/v1/slots", data=pack.digest(secret.encode()).encode(),
                                allow_redirects=False) as response:
            if response.status != 200:
                raise ValueError(f"slot admission HTTP {response.status}; no automatic retry")
            instance = (await response.json())["instance"]
            if not isinstance(instance, str) or not instance.isdecimal():
                raise ValueError("missing instance identity")
        print("Waiting for the confidential worker...", file=sys.stderr, flush=True)
        async with session.ws_connect(API + "/v1/slots/stream", heartbeat=25,
                                      max_msg_size=tunnel.MESSAGE_LIMIT) as ws:
            if await ws.receive_json(timeout=290) != {"instance": instance}:
                raise ValueError("worker changed")
            ready = time.monotonic()
            print("Checking hardware and image before upload...", file=sys.stderr, flush=True)
            pins = {"project": PROJECT, "instance": instance, "image": IMAGE}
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
            result["provision_to_tls_seconds"] = round(ready - started, 3)
            result["provision_through_download_seconds"] = round(time.monotonic() - started, 3)
            return result


def submit(paths, pieces, key_file, *, education=False):
    if education and (paths or pieces):
        raise ValueError("use either --education or text inputs, never both")
    body = dataset.EDUCATION if education else dataset.inputs(paths, pieces)
    if os.name == "posix" and (key_file.stat().st_mode & 0o077 or
                               key_file.stat().st_uid != os.getuid()):
        raise ValueError("use an owner-only key file on the local computer")
    seed = pack.limited(key_file, 66).decode("ascii").strip()
    if not pack.HEX.fullmatch(seed):
        raise ValueError("expected a single-use Mindseed key")
    cache = local.cache_dir()
    pointer = cache / ("slot-" + pack.digest(("cache:" + seed).encode()) + ".json")
    if pointer.exists():
        previous = json.loads(pack.limited(pointer, 512))
        if previous["data"] != pack.digest(body):
            raise ValueError("this key already trained on a different input")
        path = local.cached(cache, previous["build_id"])
        if not path:
            raise ValueError("local result missing; this key is spent")
        return {"cache_hit": True, "path": str(path), "build_id": path.stem}
    try:
        result = asyncio.run(exchange(seed, body))
    except (aiohttp.ClientError, http.client.HTTPException, OSError, CryptoError) as exc:
        raise ValueError(f"slot failed ({type(exc).__name__}); check status before retry") from None
    pack.atomic(pointer, pack.canonical({"data": pack.digest(body), "build_id": result["build_id"]}))
    return result
