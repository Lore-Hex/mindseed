# SPDX-License-Identifier: Apache-2.0
"""Build fixed-vocabulary Hopper and Blackwell kernels offline. No GPU required."""
import ctypes as c
import hashlib
import sysconfig
from pathlib import Path


def check(code):
    if code:
        raise RuntimeError(f"NVRTC failed: {code}")


def compile_one(lib, source, arch, name=b"loss.cu"):
    prog = c.c_void_p()
    check(lib.nvrtcCreateProgram(c.byref(prog), source, name, 0, None, None))
    try:
        flags = (c.c_char_p * 2)(b"--std=c++17", f"--gpu-architecture=sm_{arch}".encode())
        status = lib.nvrtcCompileProgram(prog, len(flags), flags)
        size = c.c_size_t()
        check(lib.nvrtcGetProgramLogSize(prog, c.byref(size)))
        log = c.create_string_buffer(size.value)
        check(lib.nvrtcGetProgramLog(prog, log))
        if log.value:
            print(log.value.decode(), flush=True)
        check(status)
        check(lib.nvrtcGetCUBINSize(prog, c.byref(size)))
        output = c.create_string_buffer(size.value)
        check(lib.nvrtcGetCUBIN(prog, output))
        if not output.raw.startswith(b"\x7fELF"):
            raise ValueError("expected a native cubin")
        return output.raw
    finally:
        check(lib.nvrtcDestroyProgram(c.byref(prog)))


if __name__ == "__main__":
    site = Path(sysconfig.get_path("platlib"))
    lib = c.CDLL(str(next(site.rglob("libnvrtc.so.13"))))
    source = Path("loss.cu").read_bytes()
    dest = Path("out")
    dest.mkdir()
    for arch in (90, 100, 103):
        cubin = compile_one(lib, source, arch)
        path = dest / f"loss-sm{arch}.cubin"
        path.write_bytes(cubin)
        print(path, hashlib.sha256(cubin).hexdigest())
    # Separate B300 experiment. Never replace the measured guest's default.
    candidate = compile_one(lib, b"#define MS_VECTOR_IO\n" + source, 103)
    path = dest / "loss-vec-sm103.cubin"
    path.write_bytes(candidate)
    print(path, hashlib.sha256(candidate).hexdigest())
    qk = compile_one(lib, Path("qk.cu").read_bytes(), 103, b"qk.cu")
    path = dest / "qk-sm103.cubin"
    path.write_bytes(qk)
    print(path, hashlib.sha256(qk).hexdigest())
    wide = compile_one(lib, b"#define MS_100M\n" + Path("qk.cu").read_bytes(), 103, b"qk.cu")
    path = dest / "qk12-sm103.cubin"
    path.write_bytes(wide)
    print(path, hashlib.sha256(wide).hexdigest())
