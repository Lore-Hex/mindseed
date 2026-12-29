# SPDX-License-Identifier: Apache-2.0
"""Cold-start public MS-50M/Span benchmark. This is NOT a private slot."""
import ctypes
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

from nacl.public import PublicKey, SealedBox

RAM = Path("/dev/shm")
WORK = RAM / "mindseed-return"
SEALED = RAM / "ms-public-sealed"
ROOT = Path(__file__).resolve().parents[1]


def inventory(csv):
    rows = [line.split(",") for line in csv.splitlines()]
    return (len(rows) == 8 and all(len(r) == 2 and "B300" in r[0]
                                   and r[1].strip().startswith("GPU-") for r in rows)
            and len({r[1].strip() for r in rows}) == 8)


def wait_for_gpus():
    # CUDA can report system-not-ready while Fabric Manager is starting.
    until = time.monotonic() + 150
    while time.monotonic() < until:
        try:
            devices = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"],
                text=True, timeout=8, stderr=subprocess.DEVNULL)
            if inventory(devices):
                driver = ctypes.CDLL("libcuda.so.1")
                count = ctypes.c_int()
                if (driver.cuInit(0) == 0 and driver.cuDeviceGetCount(ctypes.byref(count)) == 0
                        and count.value == 8):
                    return
        except (OSError, subprocess.SubprocessError):
            pass
        time.sleep(1)
    raise TimeoutError("eight B300s not ready")


def uptime():
    return float(Path("/proc/uptime").read_text().split()[0])


def main():
    os.umask(0o077)
    entered = uptime()
    os.chdir(ROOT)
    if [name for _, name in socket.if_nameindex()] != ["lo"]:
        raise RuntimeError("expected a private network namespace")
    if (subprocess.check_output(["findmnt", "-n", "-o", "FSTYPE", "--target", str(RAM)]).strip()
            != b"tmpfs" or len(Path("/proc/swaps").read_text().splitlines()) != 1):
        raise RuntimeError("expected tmpfs with no swap")
    recipient = PublicKey((ROOT / "recipient.pub").read_bytes())
    if SEALED.exists():
        raise RuntimeError("a result is already present")
    wait_for_gpus()
    ready = uptime()
    WORK.mkdir(mode=0o700)
    try:
        started = time.monotonic()
        env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "CUDA_CACHE_DISABLE": "1",
               "PYTHONDONTWRITEBYTECODE": "1", "HOME": str(WORK), "TMPDIR": str(WORK)}
        output = subprocess.check_output(
            [sys.executable, "-I", "-B", "scripts/launch_8gpu.py", "cache-span",
             "kernels", "--public-mix", "span"], timeout=440, env=env)
        info = json.loads(output)
        blob = (WORK / "ms-50m.gguf").read_bytes()
        if (info["q8_bytes"] != len(blob) or info["targets"] != 10**9
                or info["profile"] != "ms-50m" or not blob.startswith(b"GGUF")):
            raise ValueError("incomplete benchmark")
        info.update(confidential=False, attested=False, recipe="span",
                    boot_entry_s=entered, boot_cuda_s=ready, boot_export_s=uptime(),
                    process_seconds=time.monotonic() - started, sha256=hashlib.sha256(blob).hexdigest())
        data = json.dumps(info, allow_nan=False).encode() + b"\n" + blob
        ciphertext = SealedBox(recipient).encrypt(data)
        pending = WORK / "sealed"
        pending.write_bytes(ciphertext)
        os.link(pending, SEALED)
    finally:
        shutil.rmtree(WORK)


if __name__ == "__main__":
    main()
