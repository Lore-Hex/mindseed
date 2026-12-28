# SPDX-License-Identifier: Apache-2.0
"""One operator, two fixed jobs, no client-supplied code or prompts."""
import hashlib
import json
import struct

PROFILES = {"ms-50m": 49_297_408, "ms-100m": 99_307_776}
MAX_MODEL = 128 * 1024**2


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


def result(data, profile, root):
    header, gguf = data.split(b"\n", 1)
    if len(header) > 16384 or not gguf.startswith(b"GGUF") or len(gguf) > MAX_MODEL:
        raise ValueError("invalid model")
    info = json.loads(header)
    if (info["profile"] != profile or info["parameters"] != PROFILES[profile]
            or info["root"] != root or info["targets"] != 1_000_000_000
            or info["q8_bytes"] != len(gguf) or info["sha256"] != hashlib.sha256(gguf).hexdigest()):
        raise ValueError("inconsistent benchmark receipt")
    return info, gguf
