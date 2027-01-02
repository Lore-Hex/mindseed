# SPDX-License-Identifier: Apache-2.0
"""Cold-start public benchmarks. This is NOT a private slot."""
import argparse
import ctypes
import hashlib
import json
import os
import shutil
import signal
import socket
import stat
import subprocess
import sys
import time
from pathlib import Path

from nacl.public import PublicKey, SealedBox

RAM = Path("/dev/shm")
WORK = RAM / "mindseed-return"
SEALED = RAM / "ms-public-sealed"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def inventory(csv):
    rows = [line.split(",") for line in csv.splitlines()]
    return (len(rows) == 8 and all(len(r) == 2 and "B300" in r[0]
                                   and r[1].strip().startswith("GPU-") for r in rows)
            and len({r[1].strip() for r in rows}) == 8)


def wait_for_gpus():
    # CUDA can report system-not-ready while Fabric Manager is starting.
    until = time.monotonic() + 150
    previous = None
    while time.monotonic() < until:
        try:
            devices = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"],
                text=True, timeout=8, stderr=subprocess.DEVNULL)
            if inventory(devices):
                driver = ctypes.CDLL("libcuda.so.1")
                count = ctypes.c_int()
                status = driver.cuInit(0)
                if status == 0:
                    status = driver.cuDeviceGetCount(ctypes.byref(count))
                    if status == 0 and count.value == 8:
                        return
                reason = f"CUDA status={status}, device count={count.value}"
            else:
                reason = f"invalid inventory: {len(devices.splitlines())} rows, need 8 distinct B300s"
        except (OSError, subprocess.SubprocessError) as exc:
            reason = f"driver probe: {type(exc).__name__}"
        # Report transitions without leaking device UUIDs or flooding the startup log.
        if reason != previous:
            print(f"GPU readiness: {reason}", file=sys.stderr, flush=True)
            previous = reason
        time.sleep(1)
    raise TimeoutError(f"eight B300s not ready: {previous}")


def uptime():
    return float(Path("/proc/uptime").read_text().split()[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--early", action="store_true", help="Span Early with overlapped runtime imports")
    mode.add_argument("--pair", action="store_true", help="fresh Format then Reason training processes")
    mode.add_argument("--format-200", action="store_true", help="one cold public Format 200 trial")
    mode.add_argument("--format-trial", choices=("format-floor", "format-science", "format-group",
                                                "format-scale", "format-10", "format-14",
                                                "format-induction", "format-contrast", "format-wsp",
                                                "format-editor", "format-tools", "format-corrections",
                                                "format-wsp100", "format-restarts", "format-balanced1b",
                                                "format-bridge1b", "format-relay1b",
                                                "format-contrast1b", "format-evidence1b",
                                                "format-trace1b", "format-distill500",
                                                "format-anchor1b", "format-boundary1b", "format-blind1b",
                                                "format-focus1b", "format-reason1b", "format-clarity1b",
                                                "format-density1b", "format-hinge1b"))
    mode.add_argument("--reading-billion", action="store_true",
                      help="three public 1B trials on one node, fresh processes and recipients")
    mode.add_argument("--published-billion", action="store_true",
                      help="compare paired source passages, rewrites and SYNTH")
    mode.add_argument("--short-reader", action="store_true",
                      help="one-seventh budget, dense lessons and two matching controls")
    args = parser.parse_args()
    os.umask(0o077)
    os.chdir(ROOT)
    if [name for _, name in socket.if_nameindex()] != ["lo"]:
        raise RuntimeError("expected a private network namespace")
    if (subprocess.check_output(["findmnt", "-n", "-o", "FSTYPE", "--target", str(RAM)]).strip()
            != b"tmpfs" or len(Path("/proc/swaps").read_text().splitlines()) != 1):
        raise RuntimeError("expected tmpfs with no swap")
    if args.short_reader:
        from bench_8gpu import SHORT_RUNS
        return run_jobs(SHORT_RUNS, sequential=True)
    if args.reading_billion or args.published_billion:
        from bench_8gpu import PUBLISHED_RUNS, READING_RUNS
        return run_jobs(PUBLISHED_RUNS if args.published_billion else READING_RUNS, sequential=True)
    if args.format_trial:
        recipes = (args.format_trial,)
    elif args.format_200:
        recipes = ("format-200",)
    elif args.pair:
        recipes = ("format", "reason")
    else:
        recipes = ("span-early" if args.early else "span",)
    run_jobs(recipes)


def wait_next():
    # Time a fresh client request, not a job already in progress during download.
    marker = RAM / "ms-public-next"
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        try:
            info = marker.lstat()
        except FileNotFoundError:
            time.sleep(0.05)
            continue
        if not stat.S_ISREG(info.st_mode) or info.st_uid != 0 or info.st_size != 0:
            raise RuntimeError("invalid second request")
        return
    raise TimeoutError("missing second request")


def run_jobs(recipes, *, sequential=False):
    jobs = []
    for recipe in recipes:
        suffix = "-" + recipe if len(recipes) > 1 else ""
        recipient = PublicKey((ROOT / f"recipient{suffix}.pub").read_bytes())
        destination = SEALED.with_name(SEALED.name + suffix)
        if destination.exists() or any(recipient == key for _, key, _ in jobs):
            raise RuntimeError("stale output or duplicate recipient")
        jobs.append((recipe, recipient, destination))
    # A failed first run stops the comparison. Never reuse model or optimizer state.
    if len(jobs) > 1 and os.path.lexists(RAM / "ms-public-next"):
        raise RuntimeError("stale second request")
    for i, job in enumerate(jobs):
        if i and not sequential:
            wait_next()
        train_once(*job)


def train_once(recipe, recipient, destination):
    entered = uptime()
    online_cpus = os.sysconf("SC_NPROCESSORS_ONLN")
    overlap = recipe != "span"
    if not overlap:
        wait_for_gpus()
        ready = uptime()
    WORK.mkdir(mode=0o700)
    try:
        started = time.monotonic()
        env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "CUDA_CACHE_DISABLE": "1",
               "PYTHONDONTWRITEBYTECODE": "1", "HOME": str(WORK), "TMPDIR": str(WORK)}
        if overlap:
            env.update(MINDSEED_SPAN_BOOT="1", NCCL_SOCKET_FAMILY="AF_INET",
                       CUDA_CACHE_DISABLE="0", CUDA_CACHE_PATH=str(WORK / "cuda-cache"))
        command = [sys.executable, "-I", "-B", "scripts/launch_8gpu.py", "cache-" + recipe,
                   "kernels", "--public-mix", recipe]
        from bench_8gpu import DOUBLE_RUNS, WIDE_RECIPES, trial_budget
        wide = recipe in WIDE_RECIPES
        if wide:
            command += ["--profile", "ms-100m"]
        # Workers import PyTorch concurrently, but cannot initialize CUDA before the gate.
        with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, start_new_session=True) as child:
            try:
                if overlap:
                    wait_for_gpus()
                    ready = uptime()
                    (WORK / "gpu.ready").touch(exist_ok=False)
                output, _ = child.communicate(timeout=870 if wide else 440)
                if child.returncode:
                    raise RuntimeError("public benchmark launcher failed")
            finally:
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGKILL)
        info = json.loads(output)
        profile = "ms-100m" if wide else "ms-50m"
        blob = (WORK / (profile + ".gguf")).read_bytes()
        if (info["q8_bytes"] != len(blob) or info["targets"] != trial_budget(recipe)
                or info["profile"] != profile or not blob.startswith(b"GGUF")):
            raise ValueError("incomplete benchmark")
        midpoint = b""
        if recipe in DOUBLE_RUNS:
            midpoint = (WORK / "ms-100m-1b.gguf").read_bytes()
            if len(midpoint) != len(blob) or not midpoint.startswith(b"GGUF"):
                raise ValueError("incomplete midpoint")
            info["midpoint_sha256"] = hashlib.sha256(midpoint).hexdigest()
        info.update(confidential=False, attested=False, recipe=recipe,
                    boot_online_cpus=online_cpus, worker_cpus=len(os.sched_getaffinity(0)),
                    boot_entry_s=entered, boot_cuda_s=ready, boot_export_s=uptime(),
                    process_seconds=time.monotonic() - started, sha256=hashlib.sha256(blob).hexdigest())
        data = json.dumps(info, allow_nan=False).encode() + b"\n" + blob + midpoint
        ciphertext = SealedBox(recipient).encrypt(data)
        pending = WORK / "sealed"
        pending.write_bytes(ciphertext)
        os.link(pending, destination)
    finally:
        shutil.rmtree(WORK)


if __name__ == "__main__":
    main()
