# SPDX-License-Identifier: Apache-2.0
"""Start one fixed, isolated node without importing PyTorch a ninth time."""
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

WORKERS = 8


def worker_timeout(args):
    for recipe in ("format-corrections", "format-wsp100", "format-restarts"):
        if args == ["cache-" + recipe, "kernels", "--public-mix", recipe, "--profile", "ms-100m"]:
            return 840
    return 410


def launch(args):
    if ([name for _, name in socket.if_nameindex()] != ["lo"]
            or any(k in os.environ for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK"))):
        raise RuntimeError("expected one isolated node, not an existing process group")
    command = [sys.executable, "-I", "-B", Path(__file__).with_name("bench_8gpu.py"), *args]
    env = dict(os.environ, MASTER_ADDR="127.0.0.1", MASTER_PORT="29500",
               WORLD_SIZE=str(WORKERS), LOCAL_WORLD_SIZE=str(WORKERS),
               NCCL_SOCKET_IFNAME="=lo", NCCL_IB_DISABLE="1", OMP_NUM_THREADS="2")
    children = []
    deadline = time.monotonic() + worker_timeout(args)
    try:
        for rank in range(WORKERS):
            children.append(subprocess.Popen(command, stdin=subprocess.DEVNULL,
                                             env=dict(env, RANK=str(rank), LOCAL_RANK=str(rank))))
        while True:
            statuses = [child.poll() for child in children]
            for i, code in enumerate(statuses):
                if code not in (None, 0):
                    raise RuntimeError(f"training rank {i} exited with {code}")
            if None not in statuses:
                return
            if time.monotonic() >= deadline:
                raise TimeoutError("training deadline exceeded")
            time.sleep(0.05)
    finally:
        # Do not let one failed rank leave its peers hanging in a collective.
        for child in children:
            if child.poll() is None:
                child.kill()
        for child in children:
            child.wait()


if __name__ == "__main__":
    launch(sys.argv[1:])
