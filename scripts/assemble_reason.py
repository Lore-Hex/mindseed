# SPDX-License-Identifier: Apache-2.0
"""Replace complete Focus lessons only, preserving all positions and answer masks."""

import argparse
import hashlib
import itertools
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import assemble_focus as prior
import bench_8gpu as gpu
import reason_sources as sources
from distill500 import local, pack, reading
from relay_reader import read_frames

NAME = "format-reason1b"
DATA = Path(__file__).resolve().parents[1] / "data"
PARENT = json.loads((DATA / "focus1b/inputs.json").read_bytes())


def pool(cache, section):
    """Fragments are rejected before packing. No extra loss on generated answers."""
    out = cache / "reason1b"
    out.mkdir(mode=0o700, exist_ok=True)
    held = prior.exclusions(cache)
    tok = prior.d.tokenizer
    if section == "wiki":
        stream = sources.cross_document(cache, tok)
    elif section == "qa":
        stream = sources.multi_qa(cache, prior.d.heldout)
    else:
        from reason_lessons import lesson

        stream = (lesson(i) for i in range(1_100_000))
    used = set()
    count, rejected = Counter(), Counter()
    path = out / (section + ".bin")
    targets = 0
    limit = {"wiki": 162_000_000, "qa": 35_000_000, "rules": 205_000_000}[section]
    with path.open("xb") as fp:
        for batch in itertools.batched(stream, 512):
            ids = tok.encode([x[1] for x in batch], add_bos=True, add_eos=True, num_threads=4)
            for (name, text), row in zip(batch, ids, strict=True):
                if not 80 <= len(row) <= 1024 or min(row[1:-1]) < 3:
                    rejected["encoding"] += 1
                    continue
                if held(text):
                    rejected["held"] += 1
                    continue
                values = np.asarray(row, dtype="<u2")
                key = hashlib.sha256(values).digest()
                if key in used:
                    rejected["duplicate"] += 1
                    continue
                used.add(key)
                family = name.encode("ascii")
                fp.write(bytes([len(family)]) + family)
                fp.write(len(row).to_bytes(2, "little"))
                fp.write(values)
                targets += len(row)
                count[name] += 1
            if len(used) // 50000 != (len(used) - len(batch)) // 50000:
                print(section, len(used), targets, flush=True)
            if targets >= limit:
                break
    result = {
        "sha256": local.file_hash(path),
        "targets": targets,
        "records": dict(count),
        "rejected": dict(rejected),
    }
    pack.atomic(path.with_suffix(".json"), pack.canonical(result))
    print(result, flush=True)


def candidates(folder, section):
    path = folder / (section + ".bin")
    pin = json.loads(path.with_suffix(".json").read_bytes())
    with reading.checked(path, pin["sha256"]).open("rb") as fp:
        while size := fp.read(1):
            name = fp.read(size[0]).decode("ascii")
            n = int.from_bytes(fp.read(2), "little")
            raw = fp.read(n * 2)
            if not 80 <= n <= 1024 or len(raw) != n * 2:
                raise ValueError("bad candidate frame")
            yield name, raw


def slots(cache):
    """Only unweighted FAQ/tutorial slots, tracking Focus's earlier substitutions."""
    path = cache / "focus1b/build/exchange.tsv"
    changes = {}
    with reading.checked(path, PARENT["ledger_sha256"]).open() as ledger:
        for row in ledger:
            old, new = row.split()[-2:]
            changes[bytes.fromhex(old)] = bytes.fromhex(new)
    anchor = cache / "anchor1b/build/anchor.u16"
    stream = read_frames(
        np.memmap(reading.checked(anchor, prior.ANCHOR["sha256"]), mode="r", dtype="<u2")
    )
    lengths = defaultdict(list)
    for section in ("tutorial", "faq"):
        for doc in itertools.islice(stream, prior.ANCHOR["retained"][section]["records"]):
            key = hashlib.sha256(doc).digest()
            lengths[len(doc)].append(changes.pop(key, key))
    if changes:
        raise ValueError("unmatched changes")
    rng = np.random.default_rng(703)
    for group in lengths.values():
        rng.shuffle(group)
    return lengths


def select(cache):
    lengths = slots(cache)
    edits = {}
    seen = set()
    counts = Counter()
    totals = Counter()
    pools = {}
    folder = cache / "reason1b"
    # A loading signature is not established by a route assignment.
    import sentencepiece as sp

    tok = sp.SentencePieceProcessor(model_file=str(cache / "ms-50m-1b/tokenizer.model"))
    rejected = 0
    for section in ("qa", "wiki", "rules"):
        pools[section] = json.loads((folder / (section + ".json")).read_bytes())
        widths = itertools.cycle((1, 2, 3, 2, 3, 2, 2, 3))
        pending = []
        for name, raw in candidates(folder, section):
            if name == "deliveries" and "sign for loading" in tok.decode(
                np.frombuffer(raw, "<u2").tolist()
            ):
                rejected += 1
                continue
            n = len(raw) // 2
            key = hashlib.sha256(raw).digest()
            if key in seen:
                raise ValueError("repeated lesson")
            seen.add(key)
            if not pending:
                width = next(widths) if section == "rules" else 1
            pending.append((name, raw))
            if len(pending) < width:
                continue
            raw = b"".join(r for _, r in pending)
            group = [(kind, len(r) // 2) for kind, r in pending]
            pending.clear()
            n = len(raw) // 2
            if not lengths.get(n):
                continue
            edits[lengths[n].pop()] = np.frombuffer(raw, dtype="<u2")
            for kind, size in group:
                counts[kind] += 1
                totals[kind] += size
            if sum(totals.values()) >= (250_000_000 if section == "rules" else 130_000_000):
                break
        print(section, dict(totals), flush=True)
    return edits, {
        "records": dict(counts),
        "targets": dict(totals),
        "pools": pools,
        "ambiguous_removed": rejected,
    }


def build(cache):
    out = cache / "reason1b/build"
    edits, info = select(cache)
    if sum(info["targets"].values()) < 200_000_000:
        raise ValueError("insufficient new text")
    out.mkdir(mode=0o700)
    source = cache / "focus1b/build" / gpu.FOCUS
    info["slots"] = len(edits)
    info["exchange_sha256"] = exchange_digest(edits.items())
    changed = 0

    def rank(i):
        nonlocal changed
        ids, valid = gpu.stage_cached(source, {"root": gpu.public_root(gpu.FOCUS)}, i, gpu.STEPS)
        old = ids.copy()
        prior.apply(ids, valid, edits, allow_multiple=True)
        changed += int(np.count_nonzero(ids != old))
        print("rank", i, "remaining", len(edits), flush=True)
        return ids, valid

    dest = out / NAME
    run = reading.rank_files(dest, source, rank, compressed=True)
    if edits or any(run[k] != PARENT["run"][k] for k in ("targets", "marked", "distinct_windows")):
        raise ValueError("failed exchange")
    result = dict(
        format="mindseed/reason-v1",
        previous=PARENT["run"]["sha256"],
        run=run,
        changed_tokens=changed,
        **info,
    )
    pin = DATA / "reason1b/inputs.json"
    if pin.exists() and json.loads(pin.read_bytes()) != result:
        raise ValueError("incorrect rebuild")
    pack.atomic(out / "inputs.json", pack.canonical(result))
    print(result, flush=True)


def exchange_digest(changes):
    pairs = [before + hashlib.sha256(after).digest() for before, after in changes]
    return hashlib.sha256(b"".join(sorted(pairs))).hexdigest()


def audit(cache, *, name=NAME, parent=gpu.FOCUS):
    """Reconstruct the swaps from the actual training ranks, not the selection code."""
    import audit_focus

    expected = json.loads((DATA / name.removeprefix("format-") / "inputs.json").read_bytes())
    if expected["previous"] != gpu.PUBLIC_RANKS[parent]:
        raise ValueError("wrong comparison")
    counts = Counter()
    swaps = []
    old_blocks, new_blocks = bytearray(), bytearray()
    for rank in range(gpu.GPUS):
        (old, n), (new, m) = [
            gpu.stage_cached(
                cache / recipe.removeprefix("format-") / "build" / recipe,
                {"root": gpu.public_root(recipe)},
                rank,
                gpu.STEPS,
            )
            for recipe in (parent, name)
        ]
        if not np.array_equal(n, m):
            raise ValueError("count drift")
        counts["targets"] += int(n.sum())
        counts["marked"] += int(np.count_nonzero(new[:, :, 1:] >= gpu.VOCAB))
        multi = name in (NAME, "format-density1b", "format-hinge1b")
        for before, after in audit_focus.changed(old, new, n, allow_multiple=multi):
            # Start fresh at each real BOS; never count a block across a lesson boundary.
            for raw, stream in ((before, old_blocks), (after, new_blocks)):
                for start, stop in zip(
                    np.flatnonzero(raw == 1), np.flatnonzero(raw == 2), strict=True
                ):
                    size = (stop - start - 1) // 16 * 16
                    stream.extend(raw[start + 1 : start + 1 + size].tobytes())
            counts["changed_tokens"] += int(np.count_nonzero(before != after))
            counts["replacement_targets"] += len(after)
            counts["records"] += int(np.count_nonzero(after == 1))
            swaps.append(hashlib.sha256(before).digest() + hashlib.sha256(after).digest())
    digest = hashlib.sha256(b"".join(sorted(swaps))).hexdigest()
    if (
        counts["targets"] != gpu.BUDGET
        or counts["marked"] != expected["run"]["marked"]
        or counts["records"] != sum(expected["records"].values())
        or counts["replacement_targets"] != sum(expected["targets"].values())
        or counts["changed_tokens"] != expected["changed_tokens"]
        or digest != expected["exchange_sha256"]
        or len(swaps) != expected["slots"]
    ):
        raise ValueError("audit failed")
    print(
        json.dumps(
            dict(
                counts,
                exchange_sha256=digest,
                slots=len(swaps),
                before=audit_focus.redundancy(old_blocks),
                after=audit_focus.redundancy(new_blocks),
            )
        )
    )


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("wiki", "qa", "rules", "build", "audit"))
    p.add_argument("cache", type=Path)
    args = p.parse_args()
    if args.step == "audit":
        audit(args.cache)
    elif args.step == "build":
        build(args.cache)
    else:
        pool(args.cache, args.step)
