# SPDX-License-Identifier: Apache-2.0
"""Local build plans, verified user cache and a separately installed llama.cpp."""

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import pack

# width, blocks, heads, feed-forward width, target vocabulary, context
PROFILES = {
    "ms-734k": (128, 3, 4, 352, 512, 128),
    "ms-24m": (320, 6, 8, 864, 25600, 1024),
    "ms-50m": (512, 12, 8, 1536, 8192, 1024),
    "ms-100m": (768, 12, 12, 2112, 8192, 1024),
    "ms-124m": (768, 12, 12, 2048, 25600, 1024),
    "ms-500m": (1280, 22, 20, 3456, 25600, 1024),
}
ALIASES = {"demo": "ms-734k", "124m": "ms-124m", "500m": "ms-500m"}


def plan(base: dict, delta: dict | None, *, profile: str, steps: int, batch: int,
         accum: int, seed: int, quant: str, device: str, every: int) -> dict:
    if min(steps, batch, accum) < 1 or every < 2 or not 0 <= seed < 2**32:
        raise ValueError("steps, batch and accum must be positive; delta-every >= 2; uint32 seed")
    profile = ALIASES.get(profile, profile)
    dims = PROFILES[profile]
    return {
        "recipe": "mindseed-v1-spm-bpe-qknorm-adamw",
        "base": base["root"], "delta": delta["root"] if delta else None,
        "profile": profile, "dims": list(dims), "steps": steps, "batch": batch,
        "accum": accum, "seed": seed, "quant": quant, "device": device,
        "delta_every": every if delta else None,
        "tokens": steps * batch * accum * dims[-1],
    }


def key(recipe: dict) -> str:
    return pack.digest(b"mindseed-build-v1\x00" + pack.canonical(recipe))


def cache_dir() -> Path:
    cache = Path.home() / ".mindseed" / "cache"
    cache.mkdir(parents=True, mode=0o700, exist_ok=True)
    if cache.is_symlink() or not cache.is_dir():
        raise ValueError("invalid cache directory")
    if os.name == "posix" and (cache.stat().st_uid != os.getuid() or cache.stat().st_mode & 0o077):
        raise ValueError(f"make the cache private first: chmod 700 {cache}")
    return cache


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_build(cache: Path, build_id: str) -> tuple[Path, dict] | None:
    """Return the model and the plan from the same verified receipt."""
    if not pack.HEX.fullmatch(build_id):
        raise ValueError("expected a full build ID")
    model = cache / f"{build_id}.gguf"
    record = cache / f"{build_id}.json"
    if not model.exists() and not record.exists():
        return None
    if model.is_symlink() or not model.is_file() or not record.is_file():
        raise ValueError("incomplete cache entry")
    receipt = json.loads(pack.limited(record, 65536))
    if (not isinstance(receipt, dict) or not isinstance(receipt.get("plan"), dict)
            or key(receipt["plan"]) != build_id
            or receipt.get("sha256") != file_hash(model)):
        raise ValueError("cache integrity check failed")
    return model, receipt["plan"]


def cached(cache: Path, build_id: str) -> Path | None:
    build = checked_build(cache, build_id)
    return build[0] if build else None


def build_ids(cache):
    # Include orphan receipts and incomplete models so a verification cannot
    # silently pass after one half of a build was lost.
    return sorted({p.stem for p in cache.iterdir()
                   if p.suffix in {".gguf", ".json"} and pack.HEX.fullmatch(p.stem)})


def resolve_id(cache, prefix):
    if pack.HEX.fullmatch(prefix):
        return prefix
    if not re.fullmatch("[0-9a-f]{12,63}", prefix):
        raise ValueError("use at least 12 hexadecimal characters of the build ID")
    matches = [k for k in build_ids(cache) if k.startswith(prefix)]
    if len(matches) != 1:
        raise ValueError("missing or ambiguous build ID; check cache list")
    return matches[0]


def inspect_cache(action, prefix=None):
    cache = cache_dir()
    ids = [resolve_id(cache, prefix)] if prefix else build_ids(cache)
    rows = []
    for build_id in ids:
        path = cache / (build_id + ".gguf")
        if action != "list":
            if cached(cache, build_id) is None:
                raise ValueError("build not in the local cache")
            if os.name == "posix" and any(
                    p.stat().st_uid != os.getuid() or p.stat().st_mode & 0o077
                    for p in (path, path.with_suffix(".json"))):
                raise ValueError("model and receipt must be private to the owner")
        record = json.loads(pack.limited(path.with_suffix(".json"), 65536))
        if (not isinstance(record, dict) or not isinstance(record.get("plan"), dict)
                or key(record["plan"]) != build_id):
            raise ValueError("invalid cache receipt")
        if action == "show":
            return {"build_id": build_id, "verified": True, "receipt": record}
        plan = record["plan"]
        if path.is_symlink() or not path.is_file():
            raise ValueError("incomplete or invalid cache entry: " + build_id[:12])
        rows.append({"build_id": build_id, "profile": plan.get("profile"),
                     "quant": plan.get("quant"), "tokens": plan.get("tokens"),
                     "recipe": plan.get("recipe"), "gguf_bytes": path.stat().st_size})
    return {"models": rows, "hashes_checked": action == "verify"}


def runtime(directory: Path, tool: str) -> Path:
    # Never look up a binary in the pack or the current working directory.
    if not directory.is_absolute():
        raise ValueError("pass an absolute --llama-dir pointing to a trusted local installation")
    exe = directory / (tool + (".exe" if os.name == "nt" else ""))
    source = Path(__file__).resolve().parents[2]
    removable = (source / "manifest.json").is_file() or (source / "training/evaluation.json").is_file()
    if removable and exe.resolve().is_relative_to(source):
        raise ValueError("do not run binaries from the USB pack")
    if not exe.is_file() or not os.access(exe, os.X_OK):
        raise ValueError(f"install {tool} locally or check --llama-dir")
    return exe


def environment() -> dict[str, str]:
    return {k: v for k, v in os.environ.items()
            if not k.startswith(("LLAMA_", "HF_", "GGML_"))}


def compile_model(recipe: dict, base: tuple[Path, dict], delta: tuple[Path, dict] | None,
                  llama_dir: Path) -> tuple[Path, bool]:
    cache = cache_dir()
    build_id = key(recipe)
    existing = cached(cache, build_id)
    if existing:
        return existing, False

    quantizer = runtime(llama_dir, "llama-quantize")
    started = time.monotonic()
    lock = cache / f"{build_id}.building"
    lock.mkdir(mode=0o700)
    try:
        if not recipe.get("mix"):
            pack.verify(*base)
        from .train import train
        with tempfile.TemporaryDirectory(dir=cache) as stage:
            raw = Path(stage) / "local-f16.gguf"
            out = Path(stage) / "local.gguf"
            metrics = train(recipe, base, delta, raw)
            subprocess.run([quantizer, raw, out, recipe["quant"], "2"], check=True,
                           env=environment(), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            with out.open("rb") as stream:
                if stream.read(4) != b"GGUF":
                    raise ValueError("quantizer did not return GGUF")
            out.chmod(0o600)
            metrics["compile_seconds"] = round(time.monotonic() - started, 3)
            metrics["gguf_bytes"] = out.stat().st_size
            receipt = {"plan": recipe, "metrics": metrics, "sha256": file_hash(out)}
            model = cache / f"{build_id}.gguf"
            out.replace(model)
            pack.atomic(model.with_suffix(".json"), pack.canonical(receipt) + b"\n")
            return model, True
    finally:
        lock.rmdir()


def completion_command(model, llama_dir, tokens, plan, decode):
    if not 1 <= tokens <= 4096:
        raise ValueError("tokens must be between 1 and 4096")
    ms50 = plan is not None and plan.get("profile") == "ms-50m"
    if decode is None:
        decode = "balanced" if ms50 else "greedy"
    cmd = [runtime(llama_dir, "llama-completion"), "--offline", "--device", "none",
           "--gpu-layers", "0", "--no-conversation", "--no-escape", "--no-warmup",
           "--no-display-prompt", "--simple-io", "--verbosity", "1", "-t", "2", "--temp", "0",
           "-m", model, "-n", str(tokens)]
    if decode == "balanced":
        # Keep deterministic selection. Penalize repeated phrases before choosing
        # the best token, without truncating output or changing the input text.
        cmd.extend(["--samplers", "penalties;dry;temperature", "--dry-multiplier", "1",
                    "--dry-penalty-last-n", "128", "--repeat-penalty", "1.08",
                    "--frequency-penalty", "0.18"])
        if ms50 and sys.platform == "darwin" and os.uname().machine == "arm64":
            # CPU only. For short Q8 runs, repacking costs more than it saves.
            cmd.extend(["--fit", "off"])
            if tokens <= 64 and plan.get("quant") == "Q8_0":
                cmd.append("--no-repack")
    elif decode != "greedy":
        raise ValueError("unknown decoding mode")
    return cmd


def run(model: Path, llama_dir: Path, prompt: str | None, tokens: int, *,
        plan: dict | None = None, decode: str | None = None) -> None:
    cmd = completion_command(model, llama_dir, tokens, plan, decode)
    # Supply each prefix through a pipe on Unix: no private text in process listings.
    if Path("/dev/stdin").exists():
        def complete(prefix: str):
            subprocess.run([*cmd, "-f", "/dev/stdin"], input=prefix.encode(),
                           check=True, env=environment())

        if prompt is not None:
            complete(prompt)
            return
        while True:
            try:
                line = input("> " if sys.stdin.isatty() else "")
            except (KeyboardInterrupt, EOFError):
                return
            if line.strip():
                complete(line)
    else:
        args = ["--interactive-first", "--interactive"] if prompt is None else ["-p", prompt]
        subprocess.run(cmd + args, check=True, env=environment())
