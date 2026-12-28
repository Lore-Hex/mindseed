# SPDX-License-Identifier: Apache-2.0
"""One operator, one fixed MS-50M job, no client-supplied code or prompts."""
import hashlib
import json
import struct

PROFILE = "ms-50m"
PARAMETERS = 49_297_408
MAX_MODEL = 64 * 1024**2
# Only documented nvidia-smi exit statuses, never error text or identifiers.
SMI_ERRORS = {n: f"boot:smi-{n}".encode("ascii") for n in
              (2, 3, 4, 6, 8, 9, 10, 12, 13, 14, 15, 255)}
STARTUP_ERRORS = {
    b"boot:sev", b"boot:nvidia", b"boot:uvm", b"boot:devices",
    b"boot:inventory", b"boot:evidence",
    b"boot:smi-timeout", b"boot:smi-exec", b"boot:smi-other", *SMI_ERRORS.values(),
    b"boot:gpu-count", b"boot:gpu-name", b"boot:gpu-uuid", b"boot:gpu-duplicate",
}


def send(conn, payload):
    conn.sendall(struct.pack(">I", len(payload)))
    conn.sendall(payload)


def receive(conn, maximum):
    def exact(size):
        data = bytearray()
        while len(data) < size:
            chunk = conn.recv(min(65536, size - len(data)))
            if not chunk:
                raise EOFError("session interrupted")
            data.extend(chunk)
        return bytes(data)
    length, = struct.unpack(">I", exact(4))
    if not 0 < length <= maximum:
        raise ValueError("invalid frame length")
    return exact(length)


def check_preload(info, expected_kernels):
    if info.get("rank_cache") is not True or info.get("kernel_sha256") != expected_kernels:
        raise ValueError("missing preloaded partition or kernel receipt")


def result(data, profile, root):
    header, gguf = data.split(b"\n", 1)
    if len(header) > 16384 or not gguf.startswith(b"GGUF") or len(gguf) > MAX_MODEL:
        raise ValueError("invalid model")
    info = json.loads(header)
    if (profile != PROFILE or info["profile"] != PROFILE or info["parameters"] != PARAMETERS
            or info["root"] != root or info["targets"] != 1_000_000_000
            or info["q8_bytes"] != len(gguf) or info["sha256"] != hashlib.sha256(gguf).hexdigest()):
        raise ValueError("inconsistent benchmark receipt")
    return info, gguf
