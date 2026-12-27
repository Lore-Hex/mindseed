# SPDX-License-Identifier: Apache-2.0
"""Confidential Space: Google-signed TDX, workload and single GPU assertions."""

import http.client
import socket
import time

import jwt

from . import pack

ISSUER = "https://confidentialcomputing.googleapis.com"
JWKS = ("https://www.googleapis.com/service_accounts/v1/metadata/jwk/"
        "signer@confidentialspace-sign.iam.gserviceaccount.com")
AUDIENCE = "mindseed/ms-734k-slot/v1"
DISPATCH_AUDIENCE = "mindseed/dispatcher/v1"
SOCKET = "/run/container_launcher/teeserver.sock"
MAX_TOKEN = 32768


class GateError(ValueError):
    """Only constant, non-sensitive codes may cross the network."""


def binding(leaf: bytes, recipient: str, key_hash: str) -> str:
    # The fresh, single-use recipient public key doubles as a 32-byte challenge.
    if not pack.HEX.fullmatch(recipient) or not pack.HEX.fullmatch(key_hash):
        raise ValueError("invalid challenge or API key digest")
    return pack.digest(pack.canonical([AUDIENCE, pack.digest(leaf), recipient, key_hash]))


def dispatch_binding(challenge: str, fingerprint: str) -> str:
    if not all(isinstance(x, str) and pack.HEX.fullmatch(x) for x in (challenge, fingerprint)):
        raise GateError("dispatcher-challenge")
    return pack.digest(pack.canonical([DISPATCH_AUDIENCE, challenge, fingerprint]))


def issue(nonce: str, *, audience=AUDIENCE) -> str:
    conn = http.client.HTTPConnection("teeserver", timeout=35)
    try:
        conn.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        conn.sock.settimeout(35)
        conn.sock.connect(SOCKET)
        body = {"audience": audience, "token_type": "OIDC", "nonces": [nonce]}
        conn.request("POST", "/v1/token", pack.canonical(body), {"Content-Type": "application/json"})
        reply = conn.getresponse()
        token = reply.read(MAX_TOKEN + 1)
        if reply.status != 200:
            raise GateError(f"launcher-http-{reply.status}")
        if not 1 <= len(token) <= MAX_TOKEN:
            raise GateError("launcher-token-size")
        return token.decode("ascii").strip()
    finally:
        conn.close()


def google_key(token: str):
    # Never discover a signing key URL from token headers.
    return jwt.PyJWKClient(JWKS, timeout=10).get_signing_key_from_jwt(token).key


def verify(token: str, *, nonce: str, image: str, project: str, instance: str) -> None:
    if (not project or not instance or not pack.HEX.fullmatch(image)
            or not pack.HEX.fullmatch(nonce) or not 1 <= len(token) <= MAX_TOKEN):
        raise ValueError("missing attestation pin")
    claims = verified_claims(token, nonce)
    gce = claims["submods"].get("gce", {})
    if (claims["submods"]["container"]["image_digest"] != "sha256:" + image
            or gce.get("project_id") != project or gce.get("instance_id") != instance):
        raise ValueError("wrong image or instance")


def verify_dispatcher(token: str, *, challenge: str, fingerprint: str,
                      image: str, project: str, instance: str) -> None:
    if (not isinstance(token, str) or not 1 <= len(token) <= MAX_TOKEN or not project
            or not isinstance(instance, str) or not instance.isdecimal()
            or not isinstance(image, str) or not pack.HEX.fullmatch(image)):
        raise GateError("dispatcher-pin")
    nonce = dispatch_binding(challenge, fingerprint)
    mods = _verified_cpu(token, nonce, DISPATCH_AUDIENCE)["submods"]
    gce = mods.get("gce")
    if (not isinstance(gce, dict) or gce.get("project_id") != project
            or gce.get("instance_id") != instance
            or mods["container"]["image_digest"] != "sha256:" + image):
        raise GateError("dispatcher-identity")


def _verified_cpu(token: str, nonce: str, audience: str) -> dict:
    try:
        key = google_key(token)
    except jwt.PyJWKClientConnectionError as exc:
        raise GateError("google-key-connection") from exc
    except (ValueError, jwt.PyJWTError, OSError) as exc:
        raise GateError("google-key-lookup") from exc
    # A newly booted TDX clock can trail the signer. Never move the
    # validity window: wait locally, rechecking the exact signed bytes.
    deadline = time.monotonic() + 20
    while True:
        try:
            claims = jwt.decode(token, key, algorithms=["RS256"], issuer=ISSUER,
                                audience=audience, options={"require": ["iat", "exp"],
                                                            "strict_aud": True})
            break
        except jwt.ImmatureSignatureError as exc:
            if time.monotonic() >= deadline:
                raise GateError("clock-not-valid") from exc
            time.sleep(0.5)
        except jwt.PyJWTError as exc:
            raise GateError("jwt-" + type(exc).__name__) from exc
    mods = claims.get("submods", {})
    if not isinstance(mods, dict) or any(not isinstance(mods.get(m, {}), dict)
                                         for m in ("container", "confidential_space", "nvidia_gpu")):
        raise GateError("submodule-schema")
    attrs = mods.get("confidential_space", {}).get("support_attributes")
    checks = {
        "freshness": 0 <= time.time() - claims["iat"] <= 90,
        "session-evidence": claims.get("eat_nonce") in (nonce, [nonce]),
        "tdx": claims.get("hwmodel") == "GCP_INTEL_TDX",
        "confidential-space": claims.get("swname") == "CONFIDENTIAL_SPACE",
        "debug-disabled": claims.get("dbgstat") == "disabled-since-boot",
        "secure-boot": claims.get("secboot") is True,
        "stable": isinstance(attrs, list) and "STABLE" in attrs,
        "image": bool(mods.get("container", {}).get("image_digest")),
    }
    for gate, passed in checks.items():
        if not passed:
            raise GateError(gate)
    return claims


def verified_claims(token: str, nonce: str) -> dict:
    claims = _verified_cpu(token, nonce, AUDIENCE)
    gpu = claims["submods"].get("nvidia_gpu", {})
    devices = gpu.get("gpus", [])
    checks = {
        "gpu-claims": bool(gpu),
        "gpu-spt": gpu.get("cc_feature") == "SPT",
        "gpu-cc-on": gpu.get("cc_mode") == "ON",
        "one-h100": (isinstance(devices, list) and len(devices) == 1
                     and isinstance(devices[0], dict)
                     and devices[0].get("hwmodel") == "GCP_NVIDIA_H100"),
    }
    for gate, passed in checks.items():
        if not passed:
            raise GateError(gate)
    return claims
