# SPDX-License-Identifier: Apache-2.0
"""Owner-only Education drive: pack readable sources, or regenerate the MS-50M token cache."""
import argparse
import json
import shutil
import stat
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from mindseed import cli, local, mix, pack


def evaluation_bytes(tok, texts):
    if len(texts) != 24 or not all(isinstance(t, str) for t in texts):
        raise ValueError("expected 24 readable evaluation excerpts")
    rows = [tok.encode(t, add_bos=True) for t in texts]
    if any(len(row) != 1025 for row in rows):
        raise ValueError("wrong evaluation length")
    return np.asarray(rows, dtype="<u2").tobytes()


def copy_text(source, dest, manifest):
    # Only allow verified text chunks. Never recursively copy a cache directory.
    pack.verify(source, manifest)
    for entry in manifest["files"]:
        for h, size in pack.sizes(entry):
            name = Path("chunks") / (h + ".zst")
            if not (dest / name).exists():
                blob = pack.limited(source / name, size + 1024**2)
                pack.unpack_block(blob, h, size)
                pack.atomic(dest / name, blob)


def verify(drive, expected):
    """Walk the media, not paths supplied by a checksum list."""
    if drive.is_symlink() or drive.is_junction() or not drive.is_dir():
        raise ValueError("expected a real drive folder")
    sums = pack.limited(drive / "SHA256SUMS", 1024**2)
    if pack.digest(sums) != expected:
        raise ValueError("wrong checksum pin")
    pending, files = [drive], []
    while pending:
        for path in pending.pop().iterdir():
            mode = path.lstat().st_mode
            if stat.S_ISDIR(mode) and not path.is_junction():
                pending.append(path)
            elif stat.S_ISREG(mode):
                if path != drive / "SHA256SUMS":
                    files.append(path)
            else:
                raise ValueError("unexpected link or non-regular entry")
    actual = checksums(drive, files)
    if actual != sums:
        raise ValueError("drive contents differ from checksum list")
    return {"files": len(files), "verified": True}


def checksums(drive, files):
    ordered = sorted(files, key=lambda p: p.relative_to(drive).as_posix())
    return "".join(f"{local.file_hash(p)}  {p.relative_to(drive).as_posix()}\n"
                   for p in ordered).encode()


def copy_sources(drive):
    # Include the reproducible CUDA build inputs, never a local build directory.
    for name in [*cli.source_files(), "scripts/education_drive.py", "scripts/prepare_mix.py",
                 "scripts/prepare_ranks.py", "scripts/bench_8gpu.py", "scripts/fused_qk.py",
                 "scripts/launch_8gpu.py",
                 "kernels/Dockerfile", "kernels/compile.py", "kernels/loss.cu", "kernels/qk.cu",
                 "data/mix.json"]:
        pack.atomic(drive / name, pack.limited(ROOT / name, 8 * 1024**2))


def build(args, drive):
    import sentencepiece as spm

    m = mix.load(args.mix, mix.MS50_ROOT)
    vocab = mix.verify(args.mix, m)
    tok = spm.SentencePieceProcessor(model_proto=vocab)
    raw = pack.limited(args.mix / "heldout.u16", 24 * 1025 * 2)
    texts = [tok.decode(row.tolist()) for row in np.frombuffer(raw, "<u2").reshape(24, 1025)]
    if evaluation_bytes(tok, texts) != raw or pack.digest(raw) != m["heldout_sha256"]:
        raise ValueError("evaluation text does not round trip")
    pack.atomic(drive / "training/evaluation.json", pack.canonical(texts))
    for root in m["roots"].values():
        path = Path("manifests") / (root + ".json")
        manifest = pack.load(args.store / path, root)
        copy_text(args.store, drive / "training", manifest)
        pack.atomic(drive / "training" / path, pack.manifest_bytes(manifest))
    library = pack.load(args.references / "manifest.json", args.reference_root)
    copy_text(args.references, drive / "references", library)
    pack.atomic(drive / "references/manifest.json", pack.manifest_bytes(library))
    copy_sources(drive)
    paths = [p for p in drive.rglob("*") if p.is_file()]
    sums = checksums(drive, paths)
    pack.atomic(drive / "SHA256SUMS", sums)
    return {"recipe": m["root"], "reference_root": library["root"],
            "sha256sums": pack.digest(sums),
            "bytes": sum(p.stat().st_size for p in paths) + len(sums)}


def rebuild(drive, folder, threads):
    import prepare_mix
    import sentencepiece as spm

    source = drive / "training"
    recipe = json.loads(pack.limited(drive / "data/mix.json", 65536))
    if (recipe["targets"] != mix.TARGETS or recipe["roots"].keys() != mix.TARGETS.keys()
            or not all(pack.HEX.fullmatch(r) for r in recipe["roots"].values())):
        raise ValueError("invalid Education recipe")
    vocab = prepare_mix.fit(recipe, source, 8192)
    pack.atomic(folder / "tokenizer.model", vocab)
    tok = spm.SentencePieceProcessor(model_proto=vocab)
    texts = json.loads(pack.limited(source / "evaluation.json", 1024**2))
    bank = evaluation_bytes(tok, texts)
    pack.atomic(folder / "heldout.u16", bank)
    recipe.update(vocab_sha256=pack.digest(vocab), heldout_sha256=pack.digest(bank), sha256={})
    for name, root in recipe["roots"].items():
        recipe["sha256"][name] = prepare_mix.tokenize(
            tok, prepare_mix.documents(source, root), folder / (name + ".u16"),
            mix.TARGETS[name], threads)
    recipe["root"] = pack.digest(pack.canonical(recipe))
    pack.atomic(folder / "mix.json", pack.canonical(recipe))
    mix.verify(folder, mix.load(folder, mix.MS50_ROOT))
    return {"recipe": recipe["root"], "targets": sum(mix.TARGETS.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    create = actions.add_parser("build")
    create.add_argument("--store", required=True, type=Path)
    create.add_argument("--mix", required=True, type=Path)
    create.add_argument("--references", required=True, type=Path)
    create.add_argument("--reference-root", required=True)
    restore = actions.add_parser("rebuild")
    restore.add_argument("--drive", type=Path, default=ROOT)
    restore.add_argument("--threads", type=int, default=8)
    check = actions.add_parser("verify")
    check.add_argument("drive", type=Path)
    check.add_argument("--expect-sums", required=True)
    for action in (create, restore):
        action.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.action == "verify":
        print(json.dumps(verify(args.drive, args.expect_sums)))
        sys.exit(0)
    if args.output.exists() or args.output.is_symlink():
        parser.error("use a fresh output directory")
    if args.action == "rebuild" and args.output.resolve().is_relative_to(args.drive.resolve()):
        parser.error("rebuild on local storage outside the drive")
    args.output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(dir=args.output.parent))
    try:
        result = (build(args, scratch) if args.action == "build"
                  else rebuild(args.drive, scratch, args.threads))
        scratch.rename(args.output)
        print(json.dumps(result))
    finally:
        if scratch.exists():
            shutil.rmtree(scratch)
