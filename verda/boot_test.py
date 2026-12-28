# SPDX-License-Identifier: Apache-2.0
"""Exercise early boot or check the preloaded disk offline. No GPU or network."""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MARKER = "MINDSEED-TEST-ROOT-EXECUTED"


def check_preload(folder, cert):
    from datetime import UTC, datetime, timedelta

    from cryptography import x509
    from cryptography.hazmat.primitives.serialization import Encoding

    sys.path[:0] = [str(HERE), str(HERE.parent / "scripts")]
    import bench_8gpu as gpu
    import image
    import prepare_ranks

    from mindseed import mix, pack

    operator = x509.load_pem_x509_certificate(pack.limited(cert, 4096))
    now = datetime.now(UTC)
    if not operator.not_valid_before_utc <= now < operator.not_valid_after_utc - timedelta(minutes=20):
        raise ValueError("operator certificate will not cover a full slot")
    image.verify_disk(folder)
    with tempfile.TemporaryDirectory() as tmp:
        # Mount just the public-input disk, never the operator directory. Nothing
        # from the image is executed: use the checkout's independently pinned reader.
        subprocess.run([
            "docker", "run", "--rm", "--network=none", "--pull=never", "--read-only",
            "--platform=linux/amd64", "--cap-drop=ALL",
            "--mount", f"type=bind,src={folder.resolve()}/mindseed.raw,dst=/disk,readonly",
            "--mount", f"type=bind,src={tmp},dst=/export", "mindseed-verda:drivers",
            "unsquashfs", "-no-progress", "-no-xattrs", "-quiet", "-d", "/export/root",
            "-o", str(389 * image.MIB), "/disk", "opt/mindseed/mix",
            "opt/mindseed/kernels", "opt/mindseed/client.crt", "opt/mindseed/scripts",
            "opt/mindseed/verda", "opt/mindseed/src/mindseed/train.py",
        ], timeout=180, check=True)
        root = Path(tmp) / "root/opt/mindseed"
        if pack.limited(root / "client.crt", 4096) != operator.public_bytes(Encoding.PEM):
            raise ValueError("operator certificate mismatch")
        for name in ("scripts/bench_8gpu.py", "scripts/fused_qk.py", "scripts/launch_8gpu.py",
                     "scripts/verda_evidence.py", "src/mindseed/train.py",
                     "verda/guest.py", "verda/session.py", "verda/init"):
            if image.sha256(root / name) != image.sha256(HERE.parent / name):
                raise ValueError(f"stale guest source: {name}")
        gpu.check_preload_kernels(root / "kernels")
        inputs = root / "mix"
        expected = {"mix.json", "ranks.json", "tokenizer.model", "heldout.u16"}
        expected.update(f"rank-{rank}.bin" for rank in range(gpu.GPUS))
        if {p.name for p in inputs.iterdir()} != expected:
            raise ValueError("unexpected preloaded inputs")
        m = mix.load(inputs, mix.MS50_ROOT)
        for name, field in (("tokenizer.model", "vocab_sha256"), ("heldout.u16", "heldout_sha256")):
            if image.sha256(inputs / name) != m[field]:
                raise ValueError(f"invalid preloaded {name}")
        prepare_ranks.measure(inputs, m, gpu.stage_cached)
        print(f"Verified {gpu.GPUS} partitions, {gpu.BUDGET:,} targets, operator and worker")


def tiny():
    # This step runs only in the disposable amd64 drivers container.
    sys.path.insert(0, str(HERE))
    import image

    root = Path("/guest")
    root.mkdir()
    for name in ("dev", "sys", "proc", "run", "tmp", "boot", "usr/bin", "lib/modules",
                 "opt/mindseed/verda", "opt/mindseed/.venv/bin"):
        (root / name).mkdir(parents=True, exist_ok=True)
    for path in [Path("/usr/bin/busybox"), *Path("/boot").glob("vmlinuz-*")]:
        shutil.copy(path, root / path.relative_to("/"))
    (root / "bin").symlink_to("usr/bin")
    shutil.copy(HERE / "init", root / "opt/mindseed/verda")
    src, = Path("/lib/modules").iterdir()
    shutil.copytree(src, root / "lib/modules" / src.name, symlinks=True,
                    ignore=shutil.ignore_patterns("kernel", "updates"))
    if subprocess.check_output(["modprobe", "-S", src.name, "--show-depends",
                                "squashfs"]).strip() != b"builtin squashfs":
        raise ValueError("test expects built-in squashfs")
    launcher = root / "opt/mindseed/.venv/bin/python"
    launcher.write_text(f"""#!/bin/busybox sh
/bin/busybox unshare -n /bin/busybox ip link set lo up && echo {MARKER}
exec /bin/busybox poweroff -f
""")
    launcher.chmod(0o755)
    image.build()
    for part in Path("/out").iterdir():
        shutil.copy(part, "/export")


def boot(folder, *, memory=1536, timeout=120):
    disk = folder / "mindseed.raw"
    args = ["qemu-system-x86_64", "-machine", "q35,accel=tcg", "-cpu", "max",
            "-m", str(memory), "-smp", "2", "-nodefaults", "-no-reboot", "-display", "none",
            "-serial", "stdio", "-nic", "none", "-monitor", "none",
            "-drive", f"file={disk},format=raw,if=virtio,readonly=on",
            "-kernel", folder / "vmlinuz", "-initrd", folder / "initrd.img",
            "-append", "console=ttyS0 panic=1 quiet"]
    return subprocess.run(args, capture_output=True, timeout=timeout, check=True).stdout


def boot_without_snp(folder):
    # Test the actual worker and Python dependencies without emulating a trusted CPU.
    log = boot(folder, memory=9216, timeout=480)
    verified = log.find(b"/ram/root.sq: OK")
    stopped = log.find(b"could not insert 'sev_guest': No such device")
    if not 0 <= verified < stopped < log.find(b"Power down", stopped):
        raise RuntimeError(log[-1500:])
    print("Verified full root; worker powered off without SEV hardware")


def smoke():
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        subprocess.run(["docker", "run", "--rm", "--network", "none", "--pull=never",
                        "--platform=linux/amd64", "--cap-drop=ALL",
                        "--mount", f"type=bind,src={HERE},dst=/tools,readonly",
                        "--mount", f"type=bind,src={folder},dst=/export",
                        "mindseed-verda:drivers", "python3", "-I", "-B",
                        "/tools/boot_test.py", "--in-builder"], check=True,
                       stdout=subprocess.DEVNULL, timeout=90)
        log = boot(folder)
        if MARKER.encode() not in log:
            raise RuntimeError(log[:1500])
        print("Verified root executed", flush=True)
        with (folder / "mindseed.raw").open("r+b") as f:
            # First 389 MiB are GPT alignment plus BIOS, ESP and boot partitions.
            f.seek(389 * 1024**2)
            if f.read(4) != b"hsqs":
                raise ValueError("test disk layout changed")
            f.write(b"corrupt")
        bad = boot(folder)
        if MARKER.encode() in bad or b"FAILED" not in bad:
            raise RuntimeError(bad[:1500])
        print("Corrupted root rejected before execution")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-builder", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--preloaded", nargs=2, type=Path, metavar=("BOOT", "CLIENT_CERT"))
    parser.add_argument("--boot-without-snp", action="store_true",
                        help="also boot the full checked image in QEMU (9 GiB RAM)")
    args = parser.parse_args()
    if args.boot_without_snp and not args.preloaded:
        parser.error("--boot-without-snp requires --preloaded")
    if args.in_builder:
        if not os.path.isfile("/.dockerenv") or HERE != Path("/tools"):
            raise SystemExit("builder only")
        tiny()
    elif args.preloaded:
        check_preload(*args.preloaded)
        if args.boot_without_snp:
            boot_without_snp(args.preloaded[0])
    else:
        smoke()
