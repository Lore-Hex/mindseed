# SPDX-License-Identifier: Apache-2.0
"""Issue offline. Only the printed grant digest is suitable for the service config."""
import argparse
import hashlib
import os
import secrets
from pathlib import Path


def issue(path):
    seed = secrets.token_hex(32)
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
        f.write(seed + "\n")
    credential = hashlib.sha256(("admission:" + seed).encode()).hexdigest()
    return hashlib.sha256(credential.encode()).hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key_file", type=Path)
    print(issue(p.parse_args().key_file))
