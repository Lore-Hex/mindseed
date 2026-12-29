# SPDX-License-Identifier: Apache-2.0
"""Check ConfOS TDX + one Blackwell GPU before SSH. Not a training-image verifier."""
import argparse
import base64
import hashlib
import http.client
import ipaddress
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

# https://console.confidential.ai/docs/attestation (Linux x86-64 v0.5.0)
CLI_SHA256 = "36b46497cf335e79d1d304e44f0b4ee5b9b0c77c545df0859f70432f03485421"
VERSION = "confos/ssh-host-keys/v1"


def lp(data):
    return len(data).to_bytes(4, "big") + data


def bound_key(answer, nonce):
    """Only decoded key bytes are signed; never copy unbound labels or comments."""
    keys = answer["ssh_host_keys"]
    if (answer["version"] != VERSION or len(nonce) != 32
            or not isinstance(keys, list) or not 1 <= len(keys) <= 8):
        raise ValueError("invalid ConfOS binding")
    data = lp(VERSION.encode()) + lp(nonce)
    pins = []
    for key in keys:
        algorithm, encoded = key.split(" ")
        raw = base64.b64decode(encoded, validate=True)
        if not raw.startswith(lp(algorithm.encode("ascii"))):
            raise ValueError("incorrect key type")
        data += lp(raw)
        if algorithm == "ssh-ed25519":
            if len(raw) != 51 or raw[15:19] != (32).to_bytes(4, "big"):
                raise ValueError("invalid Ed25519 key")
            pins.append(base64.b64encode(raw).decode("ascii"))
    if len(pins) != 1:
        raise ValueError("expected one Ed25519 host key")
    return (hashlib.sha384(data).digest() + bytes(16)).hex(), pins[0]


def require_claims(result):
    checks = ("signature_valid", "collateral_verified", "report_data_match", "mrtd_match",
              "rtmr1_match", "rtmr2_match", "rtmr3_match")
    claims = result["claims"]
    if (not all(result.get(flag) is True for flag in checks)
            or result["tcb_status"]["tcb_status"] != "UpToDate"
            or claims["platform_data"]["td_attributes_parsed"]["debug"] is not False):
        raise ValueError("unverified TDX guest")
    gpu = claims["nvidia_gpu"]
    devices = gpu["devices"]
    if (gpu["overall_ok"] is not True or gpu["nonce_binding_ok"] is not True
            or not isinstance(devices, list) or len(devices) != 1
            or devices[0]["arch"] != "BLACKWELL" or not isinstance(devices[0]["ueid"], str)
            or not devices[0]["ueid"].strip()):
        raise ValueError("unverified single Blackwell GPU")


def quote(ip, nonce):
    # ConfOS serves unauthenticated transport; verify the entire binding before use.
    conn = http.client.HTTPConnection(str(ip), 8400, timeout=15)
    try:
        body = {"nonce": base64.b64encode(nonce).decode("ascii"), "nvidia_gpu": True}
        conn.request("POST", "/attest", json.dumps(body), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"ConfOS evidence HTTP {response.status}")
        data = response.read(4 * 1024**2 + 1)
        if len(data) > 4 * 1024**2:
            raise ValueError("oversized evidence")
        return json.loads(data)
    finally:
        conn.close()


def verify(args):
    if not args.ip.is_global or args.ip.is_multicast:
        raise ValueError("expected public instance IPv4")
    for measurement in (args.mrtd, args.rtmr1, args.rtmr2):
        if not re.fullmatch("[0-9a-f]{96}", measurement):
            raise ValueError("supply trusted ConfOS reference measurements")
    launch = args.launch_key.read_bytes()
    if (not launch.startswith(b"ssh-ed25519 ") or launch.count(b"\n") != 1
            or not launch.endswith(b"\n")):
        raise ValueError("expected the unique, LF-terminated launch public key; no GPU metrics")
    rtmr3 = hashlib.sha384(bytes(48) + hashlib.sha384(launch).digest()).hexdigest()
    nonce = os.urandom(32)
    answer = quote(args.ip, nonce)
    binding, pin = bound_key(answer, nonce)
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "attestation-cli"
        code = args.verifier.read_bytes()
        if hashlib.sha256(code).hexdigest() != CLI_SHA256:
            raise ValueError("unexpected attestation-cli digest")
        binary.write_bytes(code)
        binary.chmod(0o700)
        path = Path(tmp) / "evidence.json"
        path.write_text(json.dumps(answer["attestation"], allow_nan=False))
        result = subprocess.check_output(
            [binary, "verify", "-e", path, "--expected-report-data", binding,
             "--expected-mrtd", args.mrtd, "--expected-rtmr1", args.rtmr1,
             "--expected-rtmr2", args.rtmr2, "--expected-rtmr3", rtmr3,
             "--nvidia-gpu-user-nonce", binding, "--nvidia-gpu-required",
             "--nvidia-gpu-expected-archs", "BLACKWELL"], timeout=90,
            cwd=tmp, env={"PATH": "/usr/bin:/bin", "HOME": tmp})
        require_claims(json.loads(result))
    return f"{args.ip} ssh-ed25519 {pin}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ip", type=ipaddress.IPv4Address)
    parser.add_argument("--verifier", type=Path, required=True)
    parser.add_argument("--launch-key", type=Path, required=True)
    for name in ("mrtd", "rtmr1", "rtmr2"):
        parser.add_argument("--" + name, required=True)
    print(verify(parser.parse_args()))
