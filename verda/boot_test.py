# SPDX-License-Identifier: Apache-2.0
"""Boot the real kernel and initramfs with a tiny inert payload. No GPU or network."""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MARKER = "MINDSEED-TEST-ROOT-EXECUTED"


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


def boot(folder):
    disk = folder / "mindseed.raw"
    args = ["qemu-system-x86_64", "-machine", "q35,accel=tcg", "-cpu", "max",
            "-m", "1536", "-smp", "2", "-nodefaults", "-no-reboot", "-display", "none",
            "-serial", "stdio", "-nic", "none", "-monitor", "none",
            "-drive", f"file={disk},format=raw,if=virtio,readonly=on",
            "-kernel", folder / "vmlinuz", "-initrd", folder / "initrd.img",
            "-append", "console=ttyS0 panic=1 quiet"]
    return subprocess.run(args, capture_output=True, timeout=120, check=True).stdout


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
    if parser.parse_args().in_builder:
        if not os.path.isfile("/.dockerenv") or HERE != Path("/tools"):
            raise SystemExit("builder only")
        tiny()
    else:
        smoke()
