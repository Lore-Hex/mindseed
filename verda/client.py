# SPDX-License-Identifier: Apache-2.0
"""Operator-only client. Compute references on a trusted host, never from the rental."""
import argparse
import datetime as dt
import ipaddress
import json
import math
import os
import re
import socket
import ssl
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from nacl.public import PrivateKey, SealedBox

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / d) for d in ("src", "scripts", "verda")]
import image
import session
import verda_evidence as evidence

from mindseed import mix, pack

OPERATOR = ROOT / ".local/verda-operator"
OVMF = "fea1855b6c983324246e6d3fb6642be200c0a38fd17b94884a45130ffb0b3a81"
# Verda encrypted_env_sample.txt, for the UUID in image.py and virtual EPYC-Turin.
CMDLINE = ("console=ttyS0 root=UUID=3a07f580-a938-4f98-a438-e7449a36ed7a ro net.ifnames=0 "
           "biosdevname=0 fsck.mode=auto fsck.repair=yes pci=realloc,nocrs")
# Relying-party policy only, never learned from the first host. See docs/verda.md.
GPU_MODEL = "GB110"


def appraise(folder, challenge, args):
    # Untrusted fields can only veto. Recheck the authenticated bytes in verify.
    try:
        evidence.check_platform(evidence.read(folder / "snp.bin", evidence.REPORT_SIZE))
    except ValueError as exc:
        raise ValueError(f"unverified SNP report rejected before certificate lookup: {exc}") from exc
    evidence.verify(folder, challenge, measurement=args.measurement, model=GPU_MODEL,
                    minimum_tcb=evidence.MINIMUM_TCB, checker=args.checker.resolve(strict=True),
                    nv_image=args.nv_image, platform_check=evidence.check_platform)


def keypair(folder):
    folder.mkdir(mode=0o700, parents=True)
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "benchmark-only")])
    now = dt.datetime.now(dt.UTC)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name)
            .public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - dt.timedelta(minutes=5))
            .not_valid_after(now + dt.timedelta(days=2))
            .add_extension(x509.ExtendedKeyUsage([x509.ExtendedKeyUsageOID.CLIENT_AUTH]), True)
            .sign(key, hashes.SHA256()))
    pem = serialization.Encoding.PEM
    pack.atomic(folder / "client.key", key.private_bytes(
        pem, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    pack.atomic(folder / "client.crt", cert.public_bytes(pem))


def measure(boot, firmware):
    if pack.digest(pack.limited(firmware, 4194304)) != OVMF:
        raise ValueError("wrong Verda firmware")
    image.verify_disk(boot)
    result = subprocess.check_output([
        "uvx", "--offline", "--from", "sev-snp-measure==0.0.13", "sev-snp-measure",
        "--mode", "snp", "--vcpus", "240", "--vcpu-family", "26",
        "--vcpu-model", "0", "--vcpu-stepping", "0", "--ovmf", firmware, "--kernel",
        boot / "vmlinuz", "--initrd", boot / "initrd.img", "--append", CMDLINE,
        "--output-format", "hex"], text=True, timeout=60).strip().lower()
    if not re.fullmatch("[0-9a-f]{96}", result):
        raise ValueError("invalid measurement")
    return result


def order_start(epoch):
    if epoch is None:
        return None
    now = time.time()
    if not math.isfinite(epoch) or not 0 < epoch <= now:
        raise ValueError("expected the original order time in Unix seconds")
    return time.monotonic() - (now - epoch)


def receive_models(conn, *, output, verify, started, ordered=None):
    key = PrivateKey.generate()
    recipient = bytes(key.public_key)
    challenge = evidence.nonce(recipient.hex(), pack.digest(conn.getpeercert(binary_form=True)))
    session.send(conn, recipient)
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        (folder / "snp.bin").write_bytes(session.receive(conn, evidence.REPORT_SIZE))
        (folder / "gpu.json").write_bytes(session.receive(conn, evidence.LIMIT))
        verify(folder, challenge)
    verified = time.monotonic()
    session.send(conn, bytes.fromhex(challenge))
    profile = session.PROFILE
    data = SealedBox(key).decrypt(session.receive(conn, session.MAX_MODEL + 65536))
    info, model = session.result(data, profile, mix.MS50_ROOT)
    if info.get("rank_cache") is not True:
        raise ValueError("missing preloaded partition receipt")
    cached = output / (profile + ".gguf")
    pack.atomic(cached, model)
    if image.sha256(cached) != info["sha256"]:
        cached.unlink(missing_ok=True)
        raise ValueError("cached model digest mismatch")
    now = time.monotonic()
    info.update(connect_to_verified_seconds=verified-started, job_to_cache_seconds=now-verified,
                connect_to_cache_seconds=now-started)
    # Only the operator can measure provisioning. A guest cannot report a cold start.
    for key in ("order_to_connect_seconds", "order_to_cache_seconds", "under_five_minutes"):
        info.pop(key, None)
    if ordered is not None:
        info.update(order_to_connect_seconds=started-ordered, order_to_cache_seconds=now-ordered,
                    under_five_minutes=now-ordered < 300)
    pack.atomic(output / (profile + ".json"), pack.canonical(info))
    session.send(conn, bytes.fromhex(info["sha256"]))
    print(json.dumps(info), flush=True)


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    actions = p.add_subparsers(dest="action", required=True)
    keys = actions.add_parser("keypair")
    compute = actions.add_parser("measure")
    compute.add_argument("boot", type=Path)
    compute.add_argument("firmware", type=Path)
    job = actions.add_parser("receive")
    for command in (keys, job):
        command.add_argument("--operator-dir", type=Path, default=OPERATOR)
    job.add_argument("--order-epoch", type=float,
                     help="Unix seconds recorded immediately before ordering the rental")
    job.add_argument("address", type=ipaddress.IPv4Address)
    job.add_argument("--measurement", required=True)
    job.add_argument("--checker", type=Path, required=True)
    job.add_argument("--nv-image", help="local Linux NVIDIA verifier image ID on a Mac")
    job.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.action == "keypair":
        keypair(args.operator_dir)
        return
    if args.action == "measure":
        print(measure(args.boot, args.firmware))
        return
    ordered = order_start(args.order_epoch)
    args.output.mkdir(mode=0o700, parents=True)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    # Only the dedicated, short-lived client certificate and random public challenge
    # reach this connection before the AMD report authenticates the server leaf.
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    ctx.load_cert_chain(args.operator_dir / "client.crt", args.operator_dir / "client.key")

    def verify(folder, challenge):
        appraise(folder, challenge, args)

    started = time.monotonic()
    with (socket.create_connection((str(args.address), 8443), timeout=10) as raw,
          ctx.wrap_socket(raw) as conn):
        conn.settimeout(480)
        receive_models(conn, output=args.output, verify=verify, started=started, ordered=ordered)


if __name__ == "__main__":
    main()
