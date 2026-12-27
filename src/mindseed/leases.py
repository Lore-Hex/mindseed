# SPDX-License-Identifier: Apache-2.0
"""Local capacity broker. A rented VM is never proof of attestation."""
import argparse
import fcntl
import http.client
import json
import os
import re
import socket
import socketserver
import time
import uuid
from datetime import datetime
from decimal import Decimal
from pathlib import Path

from . import pack

TIER = "h100-xlarge"
ID = re.compile(r"[a-zA-Z0-9_-]{1,128}")
PODS = "/api/volt/pods"


def cents(price):
    value = Decimal(str(price)) * 100
    if not value.is_finite() or value <= 0 or value != value.to_integral_value():
        raise ValueError("invalid price")
    return int(value)


def quote(snapshot):
    tiers = [t for t in snapshot["confidentialVm"]["tiers"] if t.get("resourceName") == TIER]
    if len(tiers) != 1:
        raise ValueError("expected one confidential 8x H100 tier")
    tier = tiers[0]
    if (tier["gpuCount"] != 8 or tier["model"] != "H100" or tier["enclave"] != "intel-tdx"
            or tier["gpuAttestation"] is not True or type(tier["available"]) is not int):
        raise ValueError("unexpected confidential tier")
    return {"tier": TIER, "available": tier["available"],
            "hourly_cents": cents(tier["pricePerHour"]), "hardstop_hours": 1}


class Voltage:
    """Fixed hosts and paths; no forwarded credentials, redirects or POST retries."""

    def __init__(self, key):
        self.key = key

    def call(self, method, path, payload=None, request_id=None):
        public = path == "/api/pricing/snapshot"
        host = "voltagegpu.com" if public else "api.voltagegpu.com"
        headers = {"Accept": "application/json"}
        if not public:
            headers["X-API-Key"] = self.key
        if request_id:
            headers["Idempotency-Key"] = request_id
        if payload:
            headers["Content-Type"] = "application/json"
        conn = http.client.HTTPSConnection(host, timeout=30)
        try:
            conn.request(method, path, json.dumps(payload) if payload else None, headers)
            response = conn.getresponse()
            if not 200 <= response.status < 300:
                raise RuntimeError(f"provider HTTP {response.status}")
            return json.loads(response.read(2**20))
        finally:
            conn.close()


class Broker:
    def __init__(self, folder, provider, *, arm=None, max_cents=0, ssh_id=None):
        self.folder, self.api = folder, provider
        self.arm, self.cap, self.ssh = arm, max_cents, ssh_id
        if arm and (str(uuid.UUID(arm)) != arm or max_cents <= 0
                    or not ssh_id or not ID.fullmatch(ssh_id)):
            raise ValueError("live mode needs a canonical UUID, price ceiling and SSH key ID")

    def save(self, state):
        pack.atomic(self.folder / "lease.json", pack.canonical(state))
        return state

    def release(self, state):
        self.save({**state, "phase": "release_pending"})
        reply = self.api.call("DELETE", PODS + "/" + state["uid"])
        if reply.get("success") is not True:
            raise RuntimeError("release not confirmed; check provider")
        return self.save({**state, "phase": "released"})

    def dispatch(self, command):
        action = command["action"]
        if action == "quote":
            return quote(self.api.call("GET", "/api/pricing/snapshot"))
        rid = command["id"]
        if not self.arm or self.arm != rid:
            raise ValueError("not armed for this lease")
        path = self.folder / "lease.json"
        if path.exists():
            state = json.loads(pack.limited(path, 4096))
            if state["id"] != rid:
                raise ValueError("use a separate directory for a separately authorized lease")
            if action == "rent" or state["phase"] == "released" or "uid" not in state:
                return state
            if not ID.fullmatch(state["uid"]):
                raise ValueError("invalid lease record")
            if action == "release":
                return self.release(state)
            if action == "status":
                pods = self.api.call("GET", PODS)
                pod = next((p for p in pods if p["id"] == state["uid"]), None)
                if pod is None:
                    return {**state, "phase": "not_listed_check_provider"}
                if not self.safe(pod.get("resource_name"), pod.get("hourly_price"),
                                 pod.get("hardstop_at"), state["started"]) or (
                        pod.get("provider") != "confidential"
                        or pod.get("confidential_compute") is not True):
                    return self.release(state)
                return {**state, "ssh_ready": pod.get("ssh_ready") is True}
            raise ValueError("unknown action")
        if action != "rent":
            raise ValueError("no lease")
        offer = self.dispatch({"action": "quote"})
        if offer["available"] < 1 or offer["hourly_cents"] > self.cap:
            raise ValueError("no qualifying stock at this ceiling")
        payload = {"provider": "confidential", "resource_name": TIER,
                   "name": "mindseed-" + rid[:12], "hardstop_hours": 1,
                   "ssh_key_uids": [self.ssh]}
        # Record uncertainty before the network call. Never guess and charge twice.
        state = self.save({"phase": "unknown_check_provider", "id": rid, "started": time.time(),
                           "private_data_allowed": False})
        reply = self.api.call("POST", PODS, payload, rid)
        uid = reply.get("workloadUid")
        if not isinstance(uid, str) or not ID.fullmatch(uid):
            raise RuntimeError("unconfirmed launch; reconcile with provider")
        state = self.save({**state, "uid": uid, "phase": "release_pending"})
        if (reply.get("success") is not True or reply.get("hardStopRequested") is not True
                or not self.safe(reply.get("resourceName"), reply.get("hourlyPrice"),
                                 reply.get("hardStopAt"), state["started"])):
            return self.release(state)
        return self.save({**state, "phase": "rented_unverified", "hardstop": reply["hardStopAt"],
                          "hourly_cents": cents(reply["hourlyPrice"])})

    def safe(self, tier, price, stop, start):
        try:
            deadline = datetime.fromisoformat(stop)
            return (tier == TIER and cents(price) <= self.cap and deadline.tzinfo is not None
                    and time.time() < deadline.timestamp() <= start + 3600 + 30)
        except (ValueError, TypeError, ArithmeticError, OverflowError):
            return False


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.connection.settimeout(10)
        try:
            command = json.loads(self.rfile.readline(1024))
            if not isinstance(command, dict) or set(command) - {"action", "id"}:
                raise ValueError("unexpected fields")
            result = self.server.broker.dispatch(command)
        except (OSError, RuntimeError, ValueError, TypeError, KeyError, ArithmeticError,
                AttributeError, http.client.HTTPException):
            # Provider responses and exception strings can contain sensitive data.
            result = {"error": "request failed or blocked; check status and provider before retrying"}
        self.wfile.write(pack.canonical(result) + b"\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["serve", "quote", "rent", "status", "release"])
    p.add_argument("--state", type=Path, required=True)
    p.add_argument("--id")
    p.add_argument("--live", action="store_true")
    p.add_argument("--max-cents", type=int, default=0)
    p.add_argument("--ssh-key-id")
    args = p.parse_args()
    os.umask(0o077)
    folder = args.state
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if folder.is_symlink() or folder.stat().st_uid != os.getuid() or folder.stat().st_mode & 0o077:
        p.error("use a private directory (0700) owned by the service user")
    address = str(folder / "broker.sock")
    if args.action != "serve":
        with socket.socket(socket.AF_UNIX) as sock:
            sock.settimeout(110)
            sock.connect(address)
            sock.sendall(pack.canonical({"action": args.action, "id": args.id}) + b"\n")
            response = json.loads(sock.makefile("rb").readline(4096))
            print(json.dumps(response))
            return int("error" in response)
    key = os.getenv("VOLT_API_KEY") if args.live else None
    if args.live and not (key and args.id and args.max_cents > 0 and args.ssh_key_id):
        p.error("live mode requires VOLT_API_KEY, --id, --max-cents and --ssh-key-id")
    with (folder / "broker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        Path(address).unlink(missing_ok=True)
        with socketserver.UnixStreamServer(address, Handler) as server:
            server.broker = Broker(folder, Voltage(key), arm=args.id if args.live else None,
                                   max_cents=args.max_cents, ssh_id=args.ssh_key_id)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                Path(address).unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
