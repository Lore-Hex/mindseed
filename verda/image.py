# SPDX-License-Identifier: Apache-2.0
"""Build a direct-boot GPT file without privileged containers, mounts or loop devices."""
import gzip
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

MIB = 1024**2


def run(*args, **kwargs):
    return subprocess.run(args, check=True, **kwargs)


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_disk(out):
    """Read back the packaged root, not just the loose inputs to sgdisk."""
    pins = json.loads((out / "hashes.json").read_bytes())
    for name in ("vmlinuz", "initrd.img", "mindseed.raw"):
        if sha256(out / name) != pins[name]:
            raise ValueError(f"incorrect SHA-256 for {name}")
    disk = out / "mindseed.raw"
    size = disk.stat().st_size - 392 * MIB
    if size % MIB or not 0 < size < 19 * 1024 * MIB:
        raise ValueError("unexpected disk size")
    with disk.open("rb") as f:
        f.seek(389 * MIB)
        root = hashlib.sha256()
        for _ in range(size // MIB):
            data = f.read(MIB)
            if len(data) != MIB:
                raise ValueError("truncated disk")
            root.update(data)
    if pins["root.sq"] != root.hexdigest():
        raise ValueError("root partition mismatch")
    with gzip.open(out / "initrd.img") as f:
        if (root.hexdigest() + "  /ram/root.sq\n").encode() not in f.read(32*MIB):
            raise ValueError("initramfs does not contain the expected root digest")


def early_boot(root, out, scratch, blocks, digest):
    kernel, = (root / "boot").glob("vmlinuz-*")
    release = kernel.name.removeprefix("vmlinuz-")
    shutil.copyfile(kernel, out / "vmlinuz")
    for name in ("bin", "dev", "proc", "sys", "ram", "newroot", "mods"):
        (scratch / name).mkdir()
    shutil.copy(root / "usr/bin/busybox", scratch / "bin/busybox")
    shutil.copy(root / "opt/mindseed/verda/init", scratch / "init")
    (scratch / "init").chmod(0o755)
    # modprobe resolves the dependency order against the target kernel, not Docker's.
    modules = []
    for name in ("virtio_pci", "virtio_blk", "loop", "squashfs"):
        deps = run("modprobe", "-d", root, "-S", release, "--show-depends",
                   name, stdout=subprocess.PIPE, text=True).stdout
        for line in deps.splitlines():
            if line.startswith("builtin "):
                continue
            kind, source = line.split()[:2]
            src = Path(source)
            if kind != "insmod" or not src.resolve().is_relative_to(root):
                raise ValueError("unexpected boot module dependency")
            dest = scratch / "mods" / src.name.removesuffix(".zst")
            if dest.name in modules:
                continue
            if src.suffix == ".zst":
                run("zstd", "-qd", src, "-o", dest)
            else:
                shutil.copyfile(src, dest)
            modules.append(dest.name)
    (scratch / "drivers").write_text("".join(m+"\n" for m in modules))
    (scratch / "blocks").write_text(str(blocks))
    (scratch / "root.sha256").write_text(f"{digest}  /ram/root.sq\n")
    names = sorted(str(path.relative_to(scratch)) for path in scratch.rglob("*"))
    archive = run("cpio", "--create", "--format=newc", "--reproducible", cwd=scratch,
                  input=("\n".join(names)+"\n").encode(), stdout=subprocess.PIPE)
    (out / "initrd.img").write_bytes(gzip.compress(archive.stdout, mtime=0))


def build():
    root, out = Path("/guest"), Path("/out")
    out.mkdir()
    squash = Path("/root.sq")
    run("mksquashfs", root, squash, "-noappend", "-no-progress", "-comp", "zstd",
        "-Xcompression-level", "2", "-b", "1M", "-processors", "6",
        "-e", "boot", "usr/src", "usr/share/doc", "usr/share/man", "var/lib/apt",
        "var/cache", "var/log", "var/lib/dkms", "root")
    blocks = (squash.stat().st_size + MIB - 1) // MIB
    if not 0 < blocks < 19 * 1024:
        raise ValueError("invalid boot payload size")
    with squash.open("ab") as f:
        f.truncate(blocks * MIB)
    digest = sha256(squash)
    scratch = Path("/early")
    scratch.mkdir()
    early_boot(root, out, scratch, blocks, digest)
    boot = Path("/boot-files")
    (boot / "lib/systemd").mkdir(parents=True)
    for name in ("vmlinuz", "initrd.img"):
        shutil.copyfile(out / name, boot / (name + "-mindseed"))
        (boot / name).symlink_to(name + "-mindseed")
    partition = Path("/boot.ext4")
    run("mkfs.ext4", "-Fq", "-L", "boot", "-U", "3a07f580-a938-4f98-a438-e7449a36ed7a",
        "-d", boot, partition, "256M")
    image = out / "mindseed.raw"
    with image.open("xb") as f:
        f.truncate((blocks + 392) * MIB)
    run("sgdisk", "-o", "-n", "1:2048:+4M", "-t", "1:ef02",
        "-n", "2:0:+128M", "-t", "2:ef00", "-n", "3:0:+256M", "-t", "3:8300",
        "-n", "4:0:0", "-t", "4:8300", image)
    with image.open("r+b") as dest:
        for part, source in ((3, partition), (4, squash)):
            info = run("sgdisk", "-i", str(part), image, text=True, stdout=subprocess.PIPE)
            start, = [int(s.split()[2]) for s in info.stdout.splitlines()
                      if s.startswith("First sector:")]
            dest.seek(start * 512)
            with source.open("rb") as payload:
                shutil.copyfileobj(payload, dest, 4 * MIB)
    run("sgdisk", "-v", image)
    receipts = {p.name: sha256(p) for p in sorted(out.iterdir())}
    (out / "hashes.json").write_text(json.dumps({**receipts, "root.sq": digest},
                                                indent=2, sort_keys=True) + "\n")
    verify_disk(out)


if __name__ == "__main__":
    build()
