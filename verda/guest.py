# SPDX-License-Identifier: Apache-2.0
"""PID 1 of the measured image. No shell, cloud-init, inbound jobs or persistent storage."""
import ipaddress
import json
import os
import re
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from nacl.public import PublicKey, SealedBox

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / d) for d in ("src", "scripts", "verda")]
import session
import verda_evidence as evidence

from mindseed import mix, pack, slot_worker


def run(*cmd, **kwargs):
    return subprocess.run(cmd, check=True, timeout=60, stdout=subprocess.PIPE,
                          text=True, **kwargs).stdout


def configure():
    for module in ("virtio_net", "virtio_scsi", "sr_mod", "sev-guest", "nvidia", "nvidia_uvm"):
        run("modprobe", module)
    for _ in range(30):
        if Path("/dev/sr0").exists():
            break
        time.sleep(1)
    # Provisioning ISO supplies routing only. Do not mount it or process user-data.
    network = run("isoinfo", "-R", "-i", "/dev/sr0", "-x", "/network-config")
    address = ipaddress.IPv4Interface(re.search(r'(?m)^\s*-\s*"?([0-9.]+/\d+)', network)[1])
    gateway = ipaddress.IPv4Address(re.search(r'(?m)^\s*via:\s*"?([0-9.]+)', network)[1])
    interface, = [p.name for p in Path("/sys/class/net").iterdir() if p.name != "lo"]
    run("ip", "link", "set", "lo", "up")
    run("ip", "link", "set", interface, "up")
    run("ip", "addr", "add", str(address), "dev", interface)
    run("ip", "route", "add", str(gateway), "dev", interface)
    run("ip", "route", "add", "default", "via", str(gateway))
    for idx in range(8):
        run("nvidia-modprobe", "-c", str(idx))
    run("nvidia-modprobe", "-u")
    # This service never runs a separate init system or logs to the root disk.
    Path("/run/lock").mkdir(exist_ok=True)
    run("nvidia-smi", "-pm", "1")
    devices = run("nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader").splitlines()
    if len(devices) != 8 or len(set(devices)) != 8 or any("B300" not in d for d in devices):
        raise ValueError("expected eight B300 devices")


def train(conn, box, profile):
    out = Path("/dev/shm/mindseed-return")
    out.mkdir(mode=0o700)
    try:
        process = subprocess.run(
            [sys.executable, "-I", "-B", "-m", "torch.distributed.run", "--standalone",
             "--nproc-per-node=8", "--max-restarts=0", ROOT / "scripts/bench_8gpu.py",
             ROOT / "mix", ROOT / "kernels", "--profile", profile, "--private-return"],
            timeout=420, check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            env={**os.environ, "NCCL_SOCKET_IFNAME": "=lo", "NCCL_IB_DISABLE": "1",
                 "OMP_NUM_THREADS": "2", "PYTHONDONTWRITEBYTECODE": "1"})
        receipt = json.loads(process.stdout)
        model = pack.limited(out / (profile + ".gguf"), session.MAX_MODEL)
        receipt["sha256"] = pack.digest(model)
        payload = pack.canonical(receipt) + b"\n" + model
        session.result(payload, profile, mix.MS50_ROOT)
        session.send(conn, box.encrypt(payload))
        if session.receive(conn, 32) != bytes.fromhex(receipt["sha256"]):
            raise ValueError("missing delivery acknowledgement")
    finally:
        shutil.rmtree(out)


def serve(conn, leaf, folder):
    recipient = session.receive(conn, 32)
    challenge = evidence.nonce(recipient.hex(), pack.digest(leaf))
    reports = folder / "proof"
    evidence.collect(reports, challenge)
    session.send(conn, evidence.read(reports / "snp.bin", evidence.REPORT_SIZE))
    session.send(conn, evidence.read(reports / "gpu.json", evidence.LIMIT))
    if session.receive(conn, 32) != bytes.fromhex(challenge):
        raise ValueError("no appraisal")
    run("nvidia-smi", "conf-compute", "-srs", "1")
    try:
        evidence.check_mode(run("nvidia-smi", "conf-compute", "-q"), ready=True)
        box = SealedBox(PublicKey(recipient))
        for profile in session.PROFILES:
            train(conn, box, profile)
    finally:
        run("nvidia-smi", "conf-compute", "-srs", "0")


def main():
    os.umask(0o077)
    os.chdir(ROOT)
    signal.signal(signal.SIGALRM, lambda *_: sys.exit(124))
    signal.alarm(1200)
    configure()
    with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp, socket.socket() as sock:
        folder = Path(tmp)
        ctx, leaf = slot_worker.identity(folder)
        ctx.load_verify_locations(cafile=str(ROOT / "client.crt"))
        ctx.verify_mode = ssl.CERT_REQUIRED
        sock.bind(("0.0.0.0", 8443))
        sock.listen(2)
        while True:
            raw, _ = sock.accept()
            with raw:
                raw.settimeout(5)
                try:
                    conn = ctx.wrap_socket(raw, server_side=True)
                except OSError:
                    continue
                with conn:
                    conn.settimeout(150)
                    serve(conn, leaf, folder)
                    return


if __name__ == "__main__":
    try:
        main()
    finally:
        # A guest halt is not a billing stop: the operator must delete the rental.
        os.execv("/bin/busybox", ["busybox", "poweroff", "-f"])
