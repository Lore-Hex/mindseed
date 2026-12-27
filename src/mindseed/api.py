# SPDX-License-Identifier: Apache-2.0
"""Single-use admissions inside Confidential Space, with an inner worker TLS tunnel."""
import asyncio
import ipaddress
import os
import secrets
import tempfile
import uuid
from pathlib import Path

import aiohttp
from aiohttp import web

from . import attest, dataset, pack, tunnel

ZONE = "us-east5-a"
REGION = "us-east5"
META = "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token"
COMPUTE = "https://compute.googleapis.com/compute/v1/projects/"


def instance(project, image, name, key_hash, *, large=False):
    base = COMPUTE + project
    ref = f"{REGION}-docker.pkg.dev/{project}/mindseed/ms-734k@sha256:{image}"
    metadata = {"tee-image-reference": ref, "tee-install-gpu-driver": "true",
                "tee-restart-policy": "Never", "tee-env-MINDSEED_KEY_SHA256": key_hash,
                "block-project-ssh-keys": "true"}
    return {
        "name": name, "machineType": f"{base}/zones/{ZONE}/machineTypes/a3-highgpu-1g",
        "networkInterfaces": [{"subnetwork": f"{base}/regions/{REGION}/subnetworks/mindseed-slot"}],
        "disks": [{"boot": True, "autoDelete": True, "type": "PERSISTENT", "mode": "READ_WRITE",
                   "initializeParams": {"diskSizeGb": "50",
                                        "diskName": name,
                                        "sourceImage": COMPUTE + "confidential-space-images/"
                                        "global/images/family/confidential-space"}}],
        "serviceAccounts": [{"email": f"mindseed-slot@{project}.iam.gserviceaccount.com",
                             "scopes": ["https://www.googleapis.com/auth/cloud-platform"]}],
        "metadata": {"items": [{"key": k, "value": v} for k, v in metadata.items()]},
        "shieldedInstanceConfig": {"enableSecureBoot": True},
        "confidentialInstanceConfig": {"confidentialInstanceType": "TDX"},
        "scheduling": {"automaticRestart": False, "instanceTerminationAction": "DELETE",
                       "maxRunDuration": {"seconds": str(dataset.VM_SECONDS_124 if large else 360)},
                       "onHostMaintenance": "TERMINATE",
                       "preemptible": True, "provisioningModel": "SPOT"},
    }


class Cloud:
    def __init__(self, session, project, image):
        self.session, self.project, self.image = session, project, image
        self.zone = COMPUTE + project + "/zones/" + ZONE
        self.bucket = f"https://storage.googleapis.com/upload/storage/v1/b/{project}-redeemed/o"

    async def call(self, method, url, *, allowed=(), **kwargs):
        async with self.session.get(META, headers={"Metadata-Flavor": "Google"},
                                    allow_redirects=False) as res:
            if res.status != 200 or res.headers.get("Metadata-Flavor") != "Google":
                raise web.HTTPServiceUnavailable(text="identity-unavailable")
            token = (await res.json())["access_token"]
        async with self.session.request(method, url, headers={"Authorization": "Bearer " + token},
                                        allow_redirects=False, **kwargs) as res:
            if res.status in allowed:
                return None
            if not 200 <= res.status < 300:
                print("provider_error", method, res.status, flush=True)
                raise web.HTTPServiceUnavailable(text="provisioning-failed")
            return await res.json()

    async def lookup(self, name):
        return await self.call("GET", self.zone + "/instances/" + name, allowed=(404,))

    async def create(self, grant, name, key_hash, *, education_image=None):
        # Durable create-only marker first. Even a crash or a lost response must
        # never result in a second paid launch. Reissue manually after review.
        receipt = await self.call("POST", self.bucket, allowed=(412,),
                                  params={"uploadType": "media", "name": grant,
                                          "ifGenerationMatch": "0"}, data=b"redeemed")
        if receipt is None:
            raise web.HTTPGone(text="already-redeemed")
        op = await self.call("POST", self.zone + "/instances",
                             params={"requestId": str(uuid.UUID(grant[:32], version=4))},
                             json=instance(self.project, education_image or self.image, name,
                                           key_hash, large=bool(education_image)))
        if op.get("error"):
            print("create_failed", op["error"]["errors"][0]["code"], flush=True)
            raise web.HTTPServiceUnavailable(text="spot-launch-failed")

    async def delete(self, name):
        await self.call("DELETE", self.zone + "/instances/" + name, allowed=(404,))

    async def connect(self, vm):
        iface, = vm["networkInterfaces"]
        ip = ipaddress.ip_address(iface["networkIP"])
        if (ip not in ipaddress.ip_network("10.78.0.0/28") or iface.get("accessConfigs")
                or not iface["subnetwork"].endswith("/subnetworks/mindseed-slot")):
            raise ValueError("unexpected worker network")
        async with asyncio.timeout(270):
            while True:
                try:
                    return await asyncio.wait_for(asyncio.open_connection(str(ip), 8443), 3)
                except OSError:
                    await asyncio.sleep(4)


def application(cloud, grants, *, education_image=None, education_grants=(), leaf=None):
    if not grants or not all(pack.HEX.fullmatch(g) for g in grants):
        raise ValueError("invalid grant hashes")
    if (education_image is not None and
            (not pack.HEX.fullmatch(education_image) or education_image == cloud.image)):
        raise ValueError("invalid 124M image")
    if education_grants and (not education_image or set(grants).intersection(education_grants)
                             or not all(pack.HEX.fullmatch(g) for g in education_grants)):
        raise ValueError("124M requires dedicated tickets and a pinned image")
    app = web.Application(client_max_size=65)
    active = set()
    mint = asyncio.Lock()

    async def evidence(req):
        if not leaf or not req.secure:
            raise web.HTTPServiceUnavailable()
        if (req.query_string or req.content_length != 64 or req.headers.get("Authorization")
                or req.headers.get("Content-Encoding")):
            raise web.HTTPBadRequest()
        challenge = (await req.read()).decode("ascii", "replace")
        if not pack.HEX.fullmatch(challenge):
            raise web.HTTPBadRequest()
        if mint.locked():
            raise web.HTTPTooManyRequests()
        fingerprint = pack.digest(leaf)
        nonce = attest.dispatch_binding(challenge, fingerprint)
        async with mint:
            try:
                token = await asyncio.to_thread(attest.issue, nonce, audience=attest.DISPATCH_AUDIENCE)
            except (OSError, ValueError):
                raise web.HTTPServiceUnavailable() from None
        return web.json_response({"token": token, "fingerprint": fingerprint},
                                 headers={"Cache-Control": "no-store"})

    def authorize(req):
        if not leaf or not req.secure:
            raise web.HTTPServiceUnavailable()
        auth = req.headers.getall("Authorization", [])
        if (req.query_string or req.headers.get("Origin") or len(auth) != 1
                or not auth[0].startswith("Bearer ") or not pack.HEX.fullmatch(auth[0][7:])):
            raise web.HTTPUnauthorized()
        grant = pack.digest(auth[0][7:].encode())
        profiles = req.headers.getall("X-Mindseed-Profile", [])
        if profiles and profiles != ["ms-124m"]:
            raise web.HTTPBadRequest()
        allowed = education_grants if profiles else grants
        if not any(secrets.compare_digest(grant, pin) for pin in allowed):
            raise web.HTTPUnauthorized()
        return grant, "mindseed-api-" + grant[:24], bool(profiles)

    async def claim(req):
        grant, name, large = authorize(req)
        if req.content_length != 64 or req.headers.get("Content-Encoding"):
            raise web.HTTPBadRequest()
        key_hash = (await req.read()).decode("ascii", "replace")
        if not pack.HEX.fullmatch(key_hash):
            raise web.HTTPBadRequest()
        vm = await cloud.lookup(name)
        if not vm:
            await cloud.create(grant, name, key_hash,
                               education_image=education_image if large else None)
        async with asyncio.timeout(110):
            while not vm or vm["status"] in ("PROVISIONING", "STAGING"):
                await asyncio.sleep(3)
                vm = await cloud.lookup(name)
        if not vm or vm["status"] != "RUNNING":
            raise web.HTTPServiceUnavailable(text="worker-unavailable")
        values = {x["key"]: x["value"] for x in vm["metadata"]["items"]}
        if (values.get("tee-env-MINDSEED_KEY_SHA256") != key_hash or
                (large and not values.get("tee-image-reference", "").endswith(
                    "@sha256:" + education_image))):
            raise web.HTTPConflict(text="different-job")
        return web.json_response({"instance": str(vm["id"])}, headers={"Cache-Control": "no-store"})

    async def stream(req):
        _, name, large = authorize(req)
        if name in active:
            raise web.HTTPConflict()
        active.add(name)
        try:
            vm = await cloud.lookup(name)
            if not vm or vm["status"] != "RUNNING":
                raise web.HTTPGone()
            ws = web.WebSocketResponse(heartbeat=20, max_msg_size=tunnel.MESSAGE_LIMIT,
                                       compress=False)
            await ws.prepare(req)
            try:
                async with asyncio.timeout(590 if large else 370):
                    reader, writer = await cloud.connect(vm)
                    try:
                        await ws.send_json({"instance": str(vm["id"])})
                        await tunnel.relay(ws, reader, writer)
                    finally:
                        writer.close()
            except (ValueError, OSError, aiohttp.ClientError):
                print("relay_ended", flush=True)
            finally:
                await ws.close()
                # Each name is unique to a permanently consumed ticket.
                await cloud.delete(name)
            return ws
        finally:
            active.discard(name)

    async def info(req):
        return web.json_response({
            "status": "ok", "profile": "ms-734k", "image": cloud.image,
            "education": {"profile": "ms-24m", "max_targets": dataset.MAX_TARGETS,
                          "windows_sha256": dataset.WINDOWS, "loop_seconds": 90},
            **({"education_124": dataset.education_124_info(education_image)}
               if education_image else {}),
            "max_text_bytes": dataset.LIMIT, "max_pieces": 16, "max_vm_seconds": 360,
            "sources": {name: {"root": root, "pieces": count}
                        for name, (root, count) in dataset.SOURCES.items()},
        })

    app.router.add_post("/v1/dispatcher-evidence", evidence)
    app.router.add_get("/v1/info", info)
    app.router.add_post("/v1/slots", claim)
    app.router.add_get("/v1/slots/stream", stream)
    return app


async def main(leaf):
    image = os.environ["WORKER_IMAGE"]
    if not pack.HEX.fullmatch(image):
        raise ValueError("invalid image")
    session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=25))
    app = application(Cloud(session, os.environ["PROJECT"], image),
                      os.environ["GRANTS"].split(":"), leaf=leaf,
                      education_image=os.environ.get("EDUCATION_IMAGE"),
                      education_grants=os.environ.get("EDUCATION_GRANTS", "").split())

    async def close(app):
        await session.close()

    app.on_cleanup.append(close)
    return app


if __name__ == "__main__":
    import resource

    from .slot_worker import identity

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if (not any(row.split()[1:3] == ["/dev/shm", "tmpfs"]
                for row in Path("/proc/mounts").read_text().splitlines())
            or len(Path("/proc/swaps").read_text().splitlines()) != 1
            or not Path(attest.SOCKET).is_socket()):
        raise RuntimeError("requires a confidential launcher, RAM-only scratch and no swap")
    with tempfile.TemporaryDirectory(dir="/dev/shm") as scratch:
        ctx, leaf = identity(Path(scratch))
    web.run_app(main(leaf), port=8443, ssl_context=ctx, access_log=None, auto_decompress=False)
