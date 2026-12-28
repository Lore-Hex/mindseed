# SPDX-License-Identifier: Apache-2.0
"""PID 1 of the measured image. No shell, cloud-init or persistent job storage."""
import ipaddress
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from nacl.public import PublicKey, SealedBox

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / d) for d in ("src", "scripts", "verda")]
import bench_8gpu
import operator_auth
import session
import verda_evidence as evidence

from mindseed import mix, pack, slot_worker

GPU_UUID = r"GPU-[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}"
RETURN_DIR = Path("/dev/shm/mindseed-return")


def run(*cmd, **kwargs):
    return subprocess.run(cmd, check=True, timeout=60, stdout=subprocess.PIPE,
                          text=True, **kwargs).stdout


def stage(name):
    # Use only constants, only before accept(). Never consume a previous status.
    if name not in {"operator", "net-drivers", "cidata", "route", "tls", "gateway",
                    "listening", "listening-late", "listening-no-reply", "listening-late-no-reply"}:
        raise ValueError("unknown boot stage")
    line = f"mindseed-boot:{name}\n"
    print(line, end="", flush=True)
    if Path("/run/boot-status-enabled").exists():
        try:
            with open("/dev/vda", "r+b", buffering=0) as disk:
                os.pwrite(disk.fileno(), line.encode().ljust(4096, b"\0"), 6 * 1024**3 + 4096)
                os.fsync(disk.fileno())
        except OSError:
            pass  # Optional diagnostics cannot change verification or job policy.


def configure():
    stage("net-drivers")
    for module in ("virtio_net", "virtio_scsi", "sr_mod"):
        run("modprobe", module)
    stage("cidata")
    for _ in range(30):
        if Path("/dev/sr0").exists() and Path("/sys/class/net/eth0").exists():
            break
        time.sleep(1)
    else:
        raise RuntimeError("provisioning media or network device missing")
    # Provisioning ISO supplies routing only. Do not mount it or process user-data.
    network = run("isoinfo", "-R", "-i", "/dev/sr0", "-x", "/network-config")
    address = ipaddress.IPv4Interface(re.search(r'(?m)^\s*-\s*"?([0-9.]+/\d+)', network)[1])
    gateway = ipaddress.IPv4Address(re.search(r'(?m)^\s*via:\s*"?([0-9.]+)', network)[1])
    # net.ifnames=0 is in the measured command line. Ignore unrelated devices.
    stage("route")
    interface = "eth0"
    run("ip", "link", "set", "lo", "up")
    run("ip", "link", "set", interface, "up")
    run("ip", "addr", "add", str(address), "dev", interface)
    run("ip", "route", "replace", str(gateway), "dev", interface)
    run("ip", "route", "replace", "default", "via", str(gateway), "dev", interface)
    return interface, address.ip, gateway


def listener_status(interface, gateway):
    # The minimal guest has no network manager generating outbound traffic.
    # Resolve just the configured next hop before waiting passively for ingress.
    # A missing ARP response is diagnostic only, never an attestation decision.
    status = "listening-late" if time.monotonic() >= 230 else "listening"
    stage("gateway")
    try:
        subprocess.run(["/bin/busybox", "arping", "-q", "-f", "-c", "3", "-w", "3",
                        "-I", interface, str(gateway)], check=True, timeout=4,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return status + "-no-reply"
    return status


def device_nodes():
    # No udev in this guest. nvidia-modprobe also creates /dev/char/M:m
    # symlinks and exits nonzero if their parent directory is missing.
    Path("/run/lock").mkdir(exist_ok=True)
    Path("/dev/char").mkdir(exist_ok=True)
    minors = range(8)
    run("nvidia-modprobe", "-c", "255", *(arg for i in minors for arg in ("-c", str(i))))
    # -u alone loads the module but does not request either UVM node.
    run("nvidia-modprobe", "-u", "-c", "0")
    nodes = ["nvidiactl", "nvidia-uvm", "nvidia-uvm-tools", *(f"nvidia{i}" for i in minors)]
    if not all(Path("/dev", name).is_char_device() for name in nodes):
        raise ValueError("missing NVIDIA character device")


def prepare_evidence(conn, reports, challenge):
    # Authenticate the operator before driver setup. No persistence daemon or
    # persistence-mode requirement for this one-shot job. ReadyState stays off.
    failure = b"boot:sev"
    try:
        run("modprobe", "sev-guest")
        failure = b"boot:nvidia"
        run("modprobe", "nvidia")
        failure = b"boot:uvm"
        run("modprobe", "nvidia_uvm")
        failure = b"boot:devices"
        device_nodes()
        failure = b"boot:inventory"
        devices = inventory()
        failure = b"boot:evidence"
        evidence.collect(reports, challenge)
        return devices
    except InventoryError as exc:
        session.send(conn, exc.code if exc.code in session.STARTUP_ERRORS else b"boot:inventory")
        raise
    except (OSError, ValueError, subprocess.SubprocessError):
        session.send(conn, failure)
        raise


class InventoryError(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(f"B300 inventory failed: {code!r}")


def inventory():
    try:
        rows = run("nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader").splitlines()
    except subprocess.TimeoutExpired:
        raise InventoryError(b"boot:smi-timeout") from None
    except subprocess.CalledProcessError as exc:
        raise InventoryError(session.SMI_ERRORS.get(exc.returncode, b"boot:smi-other")) from None
    except OSError:
        raise InventoryError(b"boot:smi-exec") from None
    if len(rows) != 8:
        raise InventoryError(b"boot:gpu-count")
    devices = set()
    for row in rows:
        name, _, uuid = row.partition(",")
        uuid = uuid.strip(" \t")
        if not re.search(r"\bB300\b", name):
            raise InventoryError(b"boot:gpu-name")
        if not re.fullmatch(GPU_UUID, uuid):
            raise InventoryError(b"boot:gpu-uuid")
        devices.add("GPU-" + uuid[4:].lower())
    if len(devices) != 8:
        raise InventoryError(b"boot:gpu-duplicate")
    return devices


def link_sections(option, devices):
    rows = run("nvidia-smi", "nvlink", option)
    parts = re.split(r"(?m)^GPU ", rows)
    if parts[0].strip() or len(parts) != 9:
        raise ValueError("incomplete NVLink device report")
    sections = {}
    for part in parts[1:]:
        title, _, body = part.partition("\n")
        match = re.fullmatch(rf"(\d+): [^\n]*\bB300\b.* \(UUID: ({GPU_UUID})\)", title)
        if not match:
            raise ValueError("unexpected NVLink header")
        sections[int(match[1])] = ("GPU-" + match[2][4:].lower(), body)
    if set(sections) != set(range(8)) or {uid for uid, _ in sections.values()} != devices:
        raise ValueError("NVLink device mismatch")
    return sections


def check_fabric(devices, *, ready):
    # R595 reports encryption per GPU, not per link. Check each device and
    # require the complete 18-link HGX B300 topology, not just the mode label.
    evidence.check_mode(run("nvidia-smi", "conf-compute", "-q"), ready=ready)
    if inventory() != devices:
        raise ValueError("GPU inventory changed")
    details = link_sections("--info", devices)
    statuses = link_sections("--status", devices)
    for index, (uuid, info) in details.items():
        status_id, status = statuses[index]
        if status_id != uuid:
            raise ValueError("NVLink device changed")
        encryption = [line.strip() for line in info.splitlines() if "NVLink Encryption" in line]
        if encryption != ["NVLink Encryption: enabled"]:
            raise ValueError("missing NVLink encryption")
        links = [line.strip() for line in status.splitlines() if line.strip().startswith("Link ")]
        active = set()
        for line in links:
            match = re.fullmatch(r"Link +(\d+): +([0-9]+(?:\.[0-9]+)?) GB/s", line)
            if not match or float(match[2]) <= 0:
                raise ValueError("inactive NVLink")
            active.add(int(match[1]))
        if len(links) != 18 or active != set(range(18)):
            raise ValueError("incomplete NVLink topology")


def isolate_training():
    # The established operator TLS socket stays in its original namespace.
    # New sockets, including the distributed TCP store, can only use loopback.
    os.unshare(os.CLONE_NEWNET)
    run("ip", "link", "set", "lo", "up")
    if [name for _, name in socket.if_nameindex()] != ["lo"]:
        raise ValueError("training network is not isolated")


def train(box, devices):
    profile = session.PROFILE
    out = RETURN_DIR
    out.mkdir(mode=0o700)
    try:
        started = time.monotonic()
        process = subprocess.run(
            [sys.executable, "-I", "-B", ROOT / "scripts/launch_8gpu.py",
             ROOT / "mix", ROOT / "kernels", "--profile", profile, "--private-return"],
            timeout=420, check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            env={**os.environ, "CUDA_CACHE_DISABLE": "1", "PYTHONDONTWRITEBYTECODE": "1"})
        receipt = json.loads(process.stdout)
        receipt["process_seconds"] = time.monotonic() - started
        session.check_preload(receipt, bench_8gpu.MEASURED_KERNELS)
        model = pack.limited(out / (profile + ".gguf"), session.MAX_MODEL)
        receipt["sha256"] = pack.digest(model)
        payload = pack.canonical(receipt) + b"\n" + model
        session.result(payload, profile, mix.MS50_ROOT)
        check_fabric(devices, ready=True)
        return box.encrypt(payload), bytes.fromhex(receipt["sha256"])
    finally:
        shutil.rmtree(out)


def serve(conn, leaf, folder):
    recipient = session.receive(conn, 32)
    challenge = evidence.nonce(recipient.hex(), pack.digest(leaf))
    reports = folder / "proof"
    devices = prepare_evidence(conn, reports, challenge)
    session.send(conn, evidence.read(reports / "snp.bin", evidence.REPORT_SIZE))
    session.send(conn, evidence.read(reports / "gpu.json", evidence.LIMIT))
    if session.receive(conn, 32) != bytes.fromhex(challenge):
        raise ValueError("no appraisal")
    check_fabric(devices, ready=False)
    isolate_training()
    try:
        run("nvidia-smi", "conf-compute", "-srs", "1")
        box = SealedBox(PublicKey(recipient))
        check_fabric(devices, ready=True)
        ciphertext, digest = train(box, devices)
    finally:
        run("nvidia-smi", "conf-compute", "-srs", "0")
    # The connection may be slow. Release only ciphertext after GPU teardown
    # and removal of the RAM-backed export; never keep ReadyState for the ACK.
    evidence.check_mode(run("nvidia-smi", "conf-compute", "-q"))
    session.send(conn, ciphertext)
    if session.receive(conn, 32) != digest:
        raise ValueError("missing delivery acknowledgement")


def main():
    os.umask(0o077)
    os.chdir(ROOT)
    signal.signal(signal.SIGALRM, lambda *_: sys.exit(124))
    signal.alarm(1200)
    stage("operator")
    ca = operator_auth.issuer(pack.limited(ROOT / "issuer.crt", 4096))
    interface, address, gateway = configure()
    stage("tls")
    with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp, socket.socket() as sock:
        folder = Path(tmp)
        ctx, leaf = slot_worker.identity(folder)
        operator_auth.require_operator(ctx, ca)
        sock.bind((str(address), 8443))
        sock.listen(2)
        stage(listener_status(interface, gateway))
        while True:
            raw, _ = sock.accept()
            with raw:
                raw.settimeout(5)
                try:
                    conn = ctx.wrap_socket(raw, server_side=True)
                except OSError:
                    continue
                with conn:
                    try:
                        operator_auth.check_peer(conn, ca)
                    except ValueError:
                        continue
                    conn.settimeout(150)
                    serve(conn, leaf, folder)
                    return


if __name__ == "__main__":
    try:
        main()
    finally:
        # A guest halt is not a billing stop: the operator must delete the rental.
        os.execv("/bin/busybox", ["busybox", "poweroff", "-f"])
