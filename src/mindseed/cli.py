# SPDX-License-Identifier: Apache-2.0
"""USB and installed entry points. Only the explicit hosted command goes online."""

import argparse
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

from . import local, mix, pack, sizing


def parser():
    p = argparse.ArgumentParser(prog="mindseed", description=__doc__)
    cmds = p.add_subparsers(dest="command", required=True)

    hosted = cmds.add_parser("hosted", help="spend one Spot ticket for a verified training job")
    hosted.add_argument("paths", nargs="*", type=Path, help="UTF-8 files, text folders or packs")
    hosted.add_argument("--piece", action="append", default=[], help="source:index:bytes")
    hosted.add_argument("--education", action="store_true",
                        help="use cached Education training windows instead of text inputs")
    hosted.add_argument("--profile", choices=("ms-24m", "ms-124m"),
                        help="Education profile (default ms-24m; ms-124m needs its own ticket)")
    hosted.add_argument("--key-file", type=Path, help="local single-use ticket, required to train")
    hosted.add_argument("--dry-run", action="store_true", help="offline preview, never redeem")
    hosted.add_argument("--check-api", action="store_true",
                        help="with --dry-run, attest the dispatcher and check the worker profile")

    cache = cmds.add_parser("cache", help="inspect locally cached models offline")
    actions = cache.add_subparsers(dest="action", required=True)
    actions.add_parser("list", help="list model IDs and sizes without hashing weights")
    actions.add_parser("show", help="verify a model and print its receipt").add_argument("build_id")
    actions.add_parser("verify", help="verify one or all models").add_argument("build_id", nargs="?")

    size = cmds.add_parser("size", help="estimate laptop fit and required training speed")
    size.add_argument("--ram-gib", type=float, help="installed RAM; defaults to local memory")
    size.add_argument("--available-gib", type=float)
    size.add_argument("--tokens", type=int, default=10**9)
    size.add_argument("--seconds", type=int, default=300)
    size.add_argument("--overhead", type=float, default=0)
    size.add_argument("--bits", type=int, choices=(4, 8), default=4)
    size.add_argument("--bandwidth-gbps", type=float, help="sustained memory GB/s")
    size.add_argument("--min-tps", type=float, default=15)
    size.add_argument("--context", type=int, default=1024)
    size.add_argument("--sustained-pflops", type=float)
    size.add_argument("--hourly-usd", type=float, help="total hourly price of all training nodes")

    build = cmds.add_parser("pack", help="package a reviewed public corpus")
    build.add_argument("folder", type=Path)
    build.add_argument("dest", type=Path)
    build.add_argument("--source", required=True)
    build.add_argument("--license", required=True, help="license declared by the curator")
    build.add_argument("--usb", action="store_true", help="also include reviewed Python source")
    build.add_argument("--references", type=Path, help="separate folder for offline retrieval only")
    build.add_argument("--reference-source", help="reference collection name")
    build.add_argument("--reference-license", help="license for the separate collection")

    for command in ("verify", "read", "lookup", "warm", "plan", "compile", "run"):
        c = cmds.add_parser(command)
        if command != "run":
            c.add_argument("base", help="pack directory or a 64-hex root with --store")
            c.add_argument("--store", type=Path, required=command == "warm")
            if command == "warm":
                pins = c.add_mutually_exclusive_group(required=True)
                pins.add_argument("--expect-root")
                pins.add_argument("--catalog", type=Path, help="operator-trusted catalog file")
            else:
                c.add_argument("--expect-root")
        if command == "read":
            c.add_argument("file", help="manifest path; emits original bytes on stdout")
            c.add_argument("--span", nargs=2, metavar=("START", "END"), type=int,
                           help="reopen a pinned lookup citation (UTF-8 bytes, end exclusive)")
        if command == "lookup":
            c.add_argument("--query", help="search terms; omit to read one line from stdin")
            c.add_argument("--delta", type=Path, help="search reviewed local notes in memory too")
            c.add_argument("--limit", type=int, default=3, help="matches per source, 1 to 10")
            c.add_argument("--cache-index", action="store_true",
                           help="keep a local word index of the pinned public base only")
            c.add_argument("--file", help="restrict matches to this exact path within the pack")
            c.add_argument("--model", help="draft an answer from matches using a cached model ID")
            c.add_argument("--llama-dir", type=Path, default=os.getenv("MINDSEED_LLAMA_DIR"))
        if command == "verify":
            c.add_argument("--usb", action="store_true", help="reject extra and altered files")
            c.add_argument("--expect-sums", help="independently trusted SHA-256 of SHA256SUMS")
        if command in ("compile", "plan"):
            c.add_argument("--mix", action="store_true", help="use a prepared local 1B mix")
            c.add_argument("--delta", type=Path, help="only a dedicated, reviewed local folder")
            c.add_argument("--delta-every", type=int, default=4, help="one personal context per N")
            c.add_argument("--profile", choices=local.PROFILES, default="ms-734k",
                           type=lambda name: local.ALIASES.get(name, name))
            c.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
            c.add_argument("--fused-adamw", action="store_true",
                           help="opt into experimental MS-50M Apple Metal AdamW")
            c.add_argument("--steps", type=int)
            c.add_argument("--batch", type=int, default=4)
            c.add_argument("--accum", type=int, default=1)
            c.add_argument("--seed", type=int, default=42)
            c.add_argument("--quant", choices=["Q8_0", "Q4_0"], default="Q8_0")
        if command in ("compile", "run"):
            c.add_argument("--llama-dir", type=Path, default=os.getenv("MINDSEED_LLAMA_DIR"),
                           help="absolute path to separately installed llama.cpp tools")
        if command == "compile":
            c.add_argument("--local", action="store_true", required=True,
                           help="train on this machine without TEE protection")
        if command == "run":
            c.add_argument("build_id")
            c.add_argument("--prompt", help="omit for interactive mode")
            c.add_argument("--tokens", type=int, default=64)
            c.add_argument("--decode", choices=("greedy", "balanced"),
                           help="balanced discourages loops (default for ms-50m only); "
                                "greedy reproduces the original decoder")
    return p


def source_files():
    paths = ["mindseed.py", "LICENSE", "NOTICE", "README.md", "SECURITY.md",
             "pyproject.toml", "uv.lock"]
    paths += ["docs/" + name + ".md"
              for name in ("education", "pilot", "leases", "sizing", "slot", "classroom", "verda")]
    paths += ["src/mindseed/" + p + ".py"
              for p in ("__init__", "pack", "local", "cli", "train", "mix", "sizing", "lookup",
                        "attest", "dataset", "slot", "tunnel", "hosted")]
    return paths


def bundle_source(dest: Path, *, references=None) -> None:
    # Positive list: never recursively copy a dev checkout, env, data, or cache.
    repo = Path(__file__).resolve().parents[2]
    if not (repo / "mindseed.py").is_file():
        raise ValueError("use the source checkout to create a USB pack")
    hashes = []
    for name in source_files():
        data = pack.limited(repo / name, 8 * 1024 * 1024)
        pack.atomic(dest / name, data)
        hashes.append(f"{pack.digest(data)}  {name}\n")
    if references:
        folder, source, license_id = references
        pack.pack(folder, dest / "references", source, license_id)
        digest = local.file_hash(dest / "references/manifest.json")
        hashes.append(f"{digest}  references/manifest.json\n")
    checksums = "".join(hashes).encode()
    pack.atomic(dest / "SHA256SUMS", checksums)


def verify_usb(folder: Path, root: str, sums: str):
    # Do not import from the target or follow a path supplied by its checksum file.
    if (not root or not sums or not pack.HEX.fullmatch(root) or not pack.HEX.fullmatch(sums)
            or folder.is_symlink() or folder.is_junction() or not folder.is_dir()):
        raise ValueError("USB verification needs a directory, --expect-root and --expect-sums")
    checksums = pack.limited(folder / "SHA256SUMS", 65536)
    if pack.digest(checksums) != sums:
        raise ValueError("source checksum pin mismatch")
    manifest = pack.load(folder / "manifest.json", root)
    names = source_files()
    expected = set(names) | {"manifest.json", "SHA256SUMS"}
    expected.update("chunks/" + h + ".zst" for f in manifest["files"] for h in f["chunks"])
    references = None
    if checksums.endswith(b"  references/manifest.json\n"):
        library = folder / "references"
        if library.is_symlink() or library.is_junction() or not library.is_dir():
            raise ValueError("missing or linked references")
        reference_bytes = pack.limited(library / "manifest.json", pack.MAX_MANIFEST)
        references = json.loads(reference_bytes.decode("utf-8"))
        pack.validate(references)
        expected.add("references/manifest.json")
        expected.update("references/chunks/" + h + ".zst"
                        for f in references["files"] for h in f["chunks"])
    directories = {p.as_posix() for name in expected for p in Path(name).parents}
    pending = [folder]
    while pending:
        for path in pending.pop().iterdir():
            name = path.relative_to(folder).as_posix()
            mode = path.lstat().st_mode
            if stat.S_ISDIR(mode) and name in directories and not path.is_junction():
                pending.append(path)
            elif stat.S_ISREG(mode) and name in expected:
                expected.remove(name)
            else:
                raise ValueError("unexpected USB entry or link")
    if expected:
        raise ValueError("missing USB files")
    actual = "".join(f"{pack.digest(pack.limited(folder / name, 8 * 1024**2))}  {name}\n"
                     for name in names)
    if references:
        actual += f"{pack.digest(reference_bytes)}  references/manifest.json\n"
    if actual.encode() != checksums:
        raise ValueError("USB source mismatch")
    pack.verify(folder, manifest)
    result = {"root": root, "pinned": True, "source_files": len(names), "usb": True,
              "files": len(manifest["files"])}
    if references:
        pack.verify(library, references)
        result["reference_root"] = references["root"]
    return result


def resolve_base(args):
    if getattr(args, "mix", False):
        if (args.store or args.delta or args.accum != 1
                or args.profile not in ("ms-50m", "ms-100m", "ms-124m")):
            raise ValueError("--mix needs a local folder, ms-50m, ms-100m or ms-124m, no delta and accum=1")
        folder = Path(args.base)
        manifest = mix.load(folder, args.expect_root)
        if (args.profile != "ms-124m") != ("heldout_sha256" in manifest):
            raise ValueError("use the mix prepared for the selected profile")
        return folder, manifest
    if args.store and args.command != "warm":
        if not pack.HEX.fullmatch(args.base):
            raise ValueError("pass a root instead of a folder with --store")
        if args.expect_root is not None and args.base != args.expect_root:
            raise ValueError("store root differs from expected root")
        return args.store, pack.load(args.store / "manifests" / (args.base + ".json"), args.base)
    folder = Path(args.base)
    return folder, pack.load(folder / "manifest.json", args.expect_root)


def execute(a):
    if a.command == "hosted":
        from . import hosted

        return hosted.submit(a.paths, a.piece, a.key_file, education=a.education, profile=a.profile,
                             dry_run=a.dry_run, check_api=a.check_api)
    if a.command == "cache":
        return local.inspect_cache(a.action, getattr(a, "build_id", None))
    if a.command == "verify" and (a.usb or a.expect_sums is not None):
        if not a.usb or a.store:
            raise ValueError("use verify DIRECTORY --usb with both independent pins")
        return verify_usb(Path(a.base), a.expect_root, a.expect_sums)
    if a.command == "size":
        ram = a.ram_gib if a.ram_gib is not None else sizing.physical_gib()
        return sizing.estimate(ram, a.available_gib, tokens=a.tokens, seconds=a.seconds,
                               overhead=a.overhead, bits=a.bits, bandwidth=a.bandwidth_gbps,
                               min_tps=a.min_tps, context=a.context, sustained_pf=a.sustained_pflops,
                               hourly_usd=a.hourly_usd)
    if a.command == "pack":
        refs = (a.references, a.reference_source, a.reference_license)
        if any(v is not None for v in refs):
            if not a.usb or not all(refs):
                raise ValueError("use --usb, --references, --reference-source and --reference-license together")
            base, library = a.folder.resolve(), a.references.resolve()
            if (library.is_relative_to(base) or base.is_relative_to(library)
                    or a.dest.resolve().is_relative_to(library)):
                raise ValueError("keep training, reference and output folders separate")

        def bundle(path):
            bundle_source(path, references=refs if a.references else None)

        m = pack.pack(a.folder, a.dest, a.source, a.license, bundle if a.usb else None)
        result = {"root": m["root"], "files": len(m["files"]),
                  "raw_bytes": sum(f["size"] for f in m["files"]),
                  "compressed_bytes": sum(p.stat().st_size for p in (a.dest / "chunks").iterdir())}
        if a.usb:
            result["source_checksums_sha256"] = local.file_hash(a.dest / "SHA256SUMS")
        if a.references:
            result["reference_root"] = pack.load(a.dest / "references/manifest.json")["root"]
        return result
    if a.command == "warm":
        folder = Path(a.base)
        pin = pack.approved_root(folder, a.catalog) if a.catalog else a.expect_root
        return {"root": pin, "new_chunks": pack.warm(folder, a.store, pin)}
    if a.command == "run":
        cache = local.cache_dir()
        build = local.checked_build(cache, local.resolve_id(cache, a.build_id))
        if build is None:
            raise ValueError("build not in the local cache")
        if not a.llama_dir:
            raise ValueError("set MINDSEED_LLAMA_DIR or pass --llama-dir")
        path, plan = build
        local.run(path, a.llama_dir, a.prompt, a.tokens, plan=plan, decode=a.decode)
        return None

    folder, m = resolve_base(a)
    if a.command == "lookup":
        from .lookup import draft, lookup

        if not (a.expect_root or a.store):
            raise ValueError("lookup requires --expect-root or a pinned root with --store")
        query = a.query if a.query is not None else sys.stdin.readline(514).removesuffix("\n")
        result = lookup(folder, m, query, delta=a.delta, persist=a.cache_index, limit=a.limit,
                        filename=a.file)
        if a.model:
            result["draft"] = draft(result, query, a.model, a.llama_dir)
        return result
    if a.command == "read":
        for i, f in enumerate(m["files"]):
            if f["path"] == a.file:
                if a.span:
                    from .lookup import excerpts

                    if not (a.expect_root or a.store):
                        raise ValueError("a citation needs a pinned root")
                    start, end = a.span
                    hit, = excerpts(folder, m, [(i, start, end - start)], False)
                    sys.stdout.buffer.write(hit["text"].encode())
                    return None
                for block in pack.read_file(folder, f):
                    sys.stdout.buffer.write(block)
                return None
        raise ValueError("file not in manifest")
    if a.command == "verify":
        pack.verify(folder, m)
        return {"root": m["root"], "files": len(m["files"]), "pinned": bool(a.expect_root or a.store)}

    if a.steps is None and a.profile != "ms-734k":
        raise ValueError("specify --steps explicitly for a large profile")
    delta = pack.scan(a.delta, "personal", "private") if a.delta else None
    plan = local.plan(m, delta, profile=a.profile, steps=160 if a.steps is None else a.steps,
                      batch=a.batch, accum=a.accum, seed=a.seed, quant=a.quant,
                      device=a.device, every=a.delta_every)
    if a.fused_adamw:
        if a.profile != "ms-50m" or a.device != "mps":
            raise ValueError("--fused-adamw requires --profile ms-50m --device mps")
        plan["fused_adamw"] = True
    if a.mix:
        budget = sum(mix.TARGETS.values())
        if (a.steps - 1) * a.batch * plan["dims"][-1] >= budget:
            raise ValueError("step count would repeat the mix")
        plan.update(recipe="mindseed-education-v1", mix=True, tokens=min(plan["tokens"], budget))
    if delta and plan["batch"] * plan["accum"] * plan["steps"] < 2:
        raise ValueError("need at least two training contexts to mix a delta")
    if a.command == "plan":
        if a.mix:
            return {"build_id": local.key(plan), "plan": plan, "full_targets": m["targets"]}
        return {"build_id": local.key(plan), "plan": plan,
                "delta_summary": pack.delta_size(m, delta)}
    if not a.llama_dir:
        raise ValueError("set MINDSEED_LLAMA_DIR or pass --llama-dir")
    base = (folder, m)
    personal = (a.delta, delta) if delta else None
    path, trained = local.compile_model(plan, base, personal, a.llama_dir)
    return {"build_id": path.stem, "cache_hit": not trained, "path": str(path),
            **json.loads(path.with_suffix(".json").read_bytes())}


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result = execute(args)
        if result is not None:
            print(json.dumps(result, indent=2))
        return 0
    except subprocess.CalledProcessError as e:
        print(f"{Path(e.cmd[0]).name} failed ({e.returncode})", file=sys.stderr)
        if e.stderr:
            print(e.stderr.decode(errors="replace")[-450:], file=sys.stderr)
        return 1
    except (ValueError, OSError, RuntimeError, ImportError) as e:
        print(f"mindseed: {e}", file=sys.stderr)
        return 1


def pack_main():
    return main(["pack", *sys.argv[1:]])
