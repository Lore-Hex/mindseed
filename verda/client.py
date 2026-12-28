# SPDX-License-Identifier: Apache-2.0
"""Operator-only client. Compute references on a trusted host, never from the rental."""
import argparse
import datetime as dt
import errno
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
import bench_8gpu
import image
import operator_auth as auth
import session
import verda_evidence as evidence

from mindseed import mix, pack

OPERATOR = ROOT / ".local/verda-issuer"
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


def certificate(key, signer, ca=None):
    root = ca is None
    label = "Mindseed Verda issuer" if root else "Mindseed Verda operator"
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, label)])
    now = dt.datetime.now(dt.UTC)
    end = (now + dt.timedelta(days=365) if root
           else min(now + auth.LIFETIME, ca.not_valid_after_utc))
    return (x509.CertificateBuilder().subject_name(name).issuer_name(name if root else ca.subject)
            .public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - auth.SKEW).not_valid_after(end)
            .add_extension(x509.BasicConstraints(root, 0 if root else None), True)
            .add_extension(x509.KeyUsage(digital_signature=not root, content_commitment=False,
                                         key_encipherment=False, data_encipherment=False,
                                         key_agreement=False, key_cert_sign=root, crl_sign=root,
                                         encipher_only=False, decipher_only=False), True)
            .add_extension(auth.CLIENT_ONLY, True)
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), False)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(
                signer.public_key()), False)
            .sign(signer, hashes.SHA256()))


def private_pem(key):
    return key.private_bytes(auth.PEM, serialization.PrivateFormat.PKCS8,
                             serialization.NoEncryption())


def keypair(folder):
    # Never replace the signer for a deployed image in place.
    folder.mkdir(mode=0o700, parents=True)
    key = ec.generate_private_key(ec.SECP256R1())
    ca = certificate(key, key)
    pack.atomic(folder / "issuer.key", private_pem(key))
    pack.atomic(folder / "issuer.crt", ca.public_bytes(auth.PEM))


def operator_context(folder, expected_issuer=None):
    ca = auth.issuer(pack.limited(folder / "issuer.crt", 4096))
    if expected_issuer is not None and ca.fingerprint(hashes.SHA256()).hex() != expected_issuer:
        raise ValueError("wrong issuer for selected image")
    path = folder / "issuer.key"
    if os.name == "posix" and (folder.stat().st_mode | path.stat().st_mode) & 0o077:
        raise ValueError("operator issuer directory and key must be private")
    signer = serialization.load_pem_private_key(pack.limited(path, 4096), password=None)
    if not isinstance(signer, ec.EllipticCurvePrivateKey) or signer.public_key() != ca.public_key():
        raise ValueError("operator issuer key mismatch")
    key = ec.generate_private_key(ec.SECP256R1())
    leaf = certificate(key, signer, ca)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    # The AMD report authenticates the server leaf before the activation ACK.
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    with tempfile.TemporaryDirectory() as tmp:
        pem = Path(tmp) / "client.pem"
        pack.atomic(pem, private_pem(key) + leaf.public_bytes(auth.PEM))
        ctx.load_cert_chain(pem)
    return ctx, ca, leaf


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


def connect_worker(address, wait):
    """Wait only for TCP readiness. Never retry an authenticated session or job."""
    if not 0 <= wait <= 300:
        raise ValueError("expected a readiness wait of 0 to 300 seconds")
    deadline = time.monotonic() + wait
    failures = {}
    last = "none"
    while True:
        remaining = deadline - time.monotonic()
        if wait and remaining <= 0:
            # A TCP failure alone cannot tell us whether the guest finished booting.
            counts = ", ".join(f"{key}={n}" for key, n in failures.items())
            raise TimeoutError(f"worker TCP connection failed within {wait}s "
                               f"before attestation ({counts}; last={last})")
        try:
            # A readiness budget must not shorten a normal connect to two
            # seconds: allow the kernel to retransmit on the same socket.
            raw = socket.create_connection((str(address), 8443),
                                           timeout=min(10, remaining) if wait else 10)
        except OSError as exc:
            if not wait or (not isinstance(exc, TimeoutError) and exc.errno not in
                            (errno.ECONNREFUSED, errno.EHOSTUNREACH, errno.ENETUNREACH)):
                raise
            last = "timeout" if isinstance(exc, TimeoutError) else errno.errorcode[exc.errno]
            failures[last] = failures.get(last, 0) + 1
            time.sleep(min(0.5, max(0, deadline - time.monotonic())))
            continue
        raw.settimeout(10)
        return raw


class TimedReturn:
    """Observe the first decrypted TLS bytes without changing session framing."""

    def __init__(self, conn):
        self.conn = conn
        self.first_byte = None

    def recv(self, size):
        data = self.conn.recv(size)
        if self.first_byte is None and data:
            self.first_byte = time.monotonic()
        return data


def receive_models(conn, *, output, verify, started, ordered=None, verify_only=False):
    connected = time.monotonic()
    key = PrivateKey.generate()
    recipient = bytes(key.public_key)
    challenge = evidence.nonce(recipient.hex(), pack.digest(conn.getpeercert(binary_form=True)))
    session.send(conn, recipient)
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        report = session.receive(conn, evidence.REPORT_SIZE)
        if report in session.STARTUP_ERRORS:
            raise ValueError(f"unattested worker stopped at {report.decode('ascii')}")
        (folder / "snp.bin").write_bytes(report)
        (folder / "gpu.json").write_bytes(session.receive(conn, evidence.LIMIT))
        collected = time.monotonic()
        verify(folder, challenge)
    verified = time.monotonic()
    if verify_only:
        # The challenge ACK authorizes GPU activation. Close without sending it.
        print(json.dumps({"evidence_verified": True, "training_authorized": False,
                          "connect_seconds": connected - started,
                          "collect_seconds": collected - connected,
                          "verify_seconds": verified - collected}), flush=True)
        return
    session.send(conn, bytes.fromhex(challenge))
    profile = session.PROFILE
    response = TimedReturn(conn)
    sealed = session.receive(response, session.MAX_MODEL + 65536)
    received = time.monotonic()
    data = SealedBox(key).decrypt(sealed)
    del sealed
    info, model = session.result(data, profile, mix.MS50_ROOT)
    session.check_preload(info, bench_8gpu.MEASURED_KERNELS)
    cached = output / (profile + ".gguf")
    pack.atomic(cached, model)
    if image.sha256(cached) != info["sha256"]:
        cached.unlink(missing_ok=True)
        raise ValueError("cached model digest mismatch")
    now = time.monotonic()
    # Non-overlapping intervals on the operator clock. The guest process
    # runs inside wait_for_result; don't count its reported time twice.
    info["client_stages_seconds"] = {
        "wait_and_tls": connected - started,
        "collect_evidence": collected - connected,
        "verify_evidence": verified - collected,
        "wait_for_result": response.first_byte - verified,
        "download": received - response.first_byte,
        "decrypt_and_cache": now - received,
    }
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
    check = actions.add_parser("check-operator", help="issue a fresh credential locally and discard it")
    compute = actions.add_parser("measure")
    compute.add_argument("boot", type=Path)
    compute.add_argument("firmware", type=Path)
    job = actions.add_parser("receive")
    for command in (keys, check, job):
        command.add_argument("--operator-dir", type=Path, default=OPERATOR)
    for command in (check, job):
        command.add_argument("--expect-issuer", help="SHA-256 of the image issuer (DER)")
    job.add_argument("--order-epoch", type=float,
                     help="Unix seconds recorded immediately before ordering the rental")
    job.add_argument("--wait-ready", type=int, default=0, metavar="SECONDS",
                     help="wait up to 300 seconds for the booting worker to listen (default: once)")
    job.add_argument("address", type=ipaddress.IPv4Address)
    job.add_argument("--measurement", required=True)
    job.add_argument("--checker", type=Path, required=True)
    job.add_argument("--nv-image", help="local Linux NVIDIA verifier image ID on a Mac")
    target = job.add_mutually_exclusive_group(required=True)
    target.add_argument("--output", type=Path)
    target.add_argument("--verify-only", action="store_true",
                        help="verify hardware evidence, then disconnect before GPU activation")
    args = p.parse_args()
    if args.action == "keypair":
        keypair(args.operator_dir)
        return
    if args.action == "measure":
        print(measure(args.boot, args.firmware))
        return
    ctx, ca, leaf = operator_context(args.operator_dir, args.expect_issuer)
    if args.action == "check-operator":
        print(json.dumps({"issuer_sha256": ca.fingerprint(hashes.SHA256()).hex(),
                          "issuer_expires": ca.not_valid_after_utc.isoformat(),
                          "client_sha256": leaf.fingerprint(hashes.SHA256()).hex(),
                          "client_expires": leaf.not_valid_after_utc.isoformat()}))
        return
    ordered = order_start(args.order_epoch)
    if args.output is not None:
        args.output.mkdir(mode=0o700, parents=True)

    def verify(folder, challenge):
        appraise(folder, challenge, args)

    started = time.monotonic()
    with (connect_worker(args.address, args.wait_ready) as raw,
          ctx.wrap_socket(raw) as conn):
        if args.verify_only:
            print(f"operator TLS established after {time.monotonic() - started:.3f}s; "
                  "evidence pending", file=sys.stderr, flush=True)
        conn.settimeout(480)
        receive_models(conn, output=args.output, verify=verify, started=started, ordered=ordered,
                       verify_only=args.verify_only)


if __name__ == "__main__":
    main()
