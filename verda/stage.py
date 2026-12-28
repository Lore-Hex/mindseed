# SPDX-License-Identifier: Apache-2.0
"""Prepare the minimal context for the private CPU builder. No cloud calls."""
import os
import subprocess
import tempfile
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives.serialization import Encoding

ROOT = Path(__file__).resolve().parents[1]
SOURCE = [
    "LICENSE", "NOTICE", "pyproject.toml", "uv.lock", "verda/cloudbuild.yaml",
    "verda/Dockerfile", "verda/Dockerfile.dockerignore", "verda/init", "verda/guest.py",
    "verda/image.py", "verda/session.py", "verda/rebuild_mix.py", "scripts/prepare_mix.py",
    "scripts/bench_8gpu.py", "scripts/fused_qk.py", "scripts/prepare_ranks.py",
    "scripts/launch_8gpu.py", "scripts/verda_evidence.py",
]
LOCAL = [
    ".local/kernels/loss-sm103.cubin", ".local/kernels/qk-sm103.cubin",
    ".local/ms-50m-1b/mix.json",
    ".local/ms-50m-1b/tokenizer.model", ".local/ms-50m-1b/heldout.u16",
]


def stage(folder):
    # Never submit a Git directory, ignored source, or the operator key, even
    # to the private staging bucket. Only use the reviewed commit for code.
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)

    head = git("rev-parse", "HEAD").strip().decode()
    modules = git("ls-tree", "--name-only", head, "src/mindseed/").decode().splitlines()
    for name in SOURCE + [m for m in modules if m.endswith(".py")]:
        dest = folder / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(git("show", head + ":" + name))
    (folder / ".dockerignore").write_bytes((folder / "verda/Dockerfile.dockerignore").read_bytes())
    for name in LOCAL + [".local/verda-operator/client.crt"]:
        path = ROOT / name
        if path.resolve(strict=True) != path or not path.is_file() or path.stat().st_size > 1048576:
            raise ValueError(f"invalid input {name}")
        data = path.read_bytes()
        if name.endswith(".crt"):
            data = x509.load_pem_x509_certificate(data).public_bytes(Encoding.PEM)
        dest = folder / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)


if __name__ == "__main__":
    os.umask(0o077)
    target = Path(tempfile.mkdtemp(prefix="mindseed-boot-"))
    stage(target)
    print(target)
