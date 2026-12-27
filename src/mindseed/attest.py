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
SOCKET = "/run/container_launcher/teeserver.sock"
MAX_TOKEN = 32768


def binding(leaf: bytes, recipient: str, key_hash: str) -> str:
    # The fresh, single-use recipient public key doubles as a 32-byte challenge.
    if not pack.HEX.fullmatch(recipient) or not pack.HEX.fullmatch(key_hash):
        raise ValueError("invalid challenge or API key digest")
    return pack.digest(pack.canonical([AUDIENCE, pack.digest(leaf), recipient, key_hash]))


def issue(nonce: str) -> str:
    conn = http.client.HTTPConnection("teeserver", timeout=15)
    try:
        conn.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        conn.sock.settimeout(15)
        conn.sock.connect(SOCKET)
        body = {"audience": AUDIENCE, "token_type": "OIDC", "nonces": [nonce]}
        conn.request("POST", "/v1/token", pack.canonical(body), {"Content-Type": "application/json"})
        reply = conn.getresponse()
        token = reply.read(MAX_TOKEN + 1)
        if reply.status != 200 or not 1 <= len(token) <= MAX_TOKEN:
            raise ValueError("Confidential Space did not issue an attestation")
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


def verified_claims(token: str, nonce: str) -> dict:
    claims = jwt.decode(token, google_key(token), algorithms=["RS256"], issuer=ISSUER,
                        audience=AUDIENCE, options={"require": ["iat", "exp"], "strict_aud": True})
    try:
        mods = claims["submods"]
        gpu = mods["nvidia_gpu"]
        attrs = mods["confidential_space"]["support_attributes"]
        valid = (
            0 <= time.time() - claims["iat"] <= 90
            and claims["eat_nonce"] in (nonce, [nonce])
            and claims["hwmodel"] == "GCP_INTEL_TDX"
            and claims["swname"] == "CONFIDENTIAL_SPACE"
            and claims["dbgstat"] == "disabled-since-boot"
            and claims["secboot"] is True
            and isinstance(attrs, list) and "STABLE" in attrs
            and mods["container"]["image_digest"]
            and gpu["cc_feature"] == "SPT" and gpu["cc_mode"] == "ON"
            and len(gpu["gpus"]) == 1 and gpu["gpus"][0]["hwmodel"] == "GCP_NVIDIA_H100"
        )
    except (KeyError, IndexError, TypeError):
        valid = False
    if not valid:
        raise ValueError("rejected workload, hardware or session evidence")
    return claims
