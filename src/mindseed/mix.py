# SPDX-License-Identifier: Apache-2.0
"""Local owner-only token cache. No model parameters or remote calls."""
import json
from pathlib import Path

from . import local, pack

TARGETS = {"fineweb-edu-dedup": 752_688_128, "cosmopedia-v2": 161_290_240,
           "python-edu": 86_021_632}
MS50_ROOT = "b2497b7b5c2e8f584349a459ef0cf677930482834df9a113781ef25e5749c13c"


def load(folder: Path, pin=None):
    m = json.loads(pack.limited(folder / "mix.json", 65536))
    if not isinstance(m, dict) or "root" not in m:
        raise ValueError("invalid training mix")
    root = m.pop("root", None)
    if (m.get("format") != "mindseed/education-1b-v1"
            or m.get("targets") != TARGETS or pack.digest(pack.canonical(m)) != root
            or (pin is not None and pin != root)):
        raise ValueError("invalid training mix or root mismatch")
    for field in ("sha256", "roots"):
        values = m.get(field)
        if (not isinstance(values, dict) or values.keys() != TARGETS.keys()
                or not all(isinstance(h, str) and pack.HEX.fullmatch(h) for h in values.values())):
            raise ValueError("invalid source digests")
    if "heldout_sha256" in m and not pack.HEX.fullmatch(str(m["heldout_sha256"])):
        raise ValueError("invalid held-out digest")
    return {**m, "root": root}


def verify(folder, m):
    if m != load(folder, m["root"]):
        raise ValueError("mix changed")
    for name, length in TARGETS.items():
        path = folder / (name + ".u16")
        if (path.is_symlink() or not path.is_file() or path.stat().st_size != 2 * (length + 1)
                or local.file_hash(path) != m["sha256"][name]):
            raise ValueError(f"token cache integrity failure: {name}")
    vocab = pack.limited(folder / "tokenizer.model", 8 * 1024 * 1024)
    if pack.digest(vocab) != m.get("vocab_sha256"):
        raise ValueError("tokenizer integrity failure")
    if "heldout_sha256" in m:
        bank = pack.limited(folder / "heldout.u16", 3 * 8 * 1025 * 2)
        if len(bank) != 3 * 8 * 1025 * 2 or pack.digest(bank) != m["heldout_sha256"]:
            raise ValueError("held-out cache integrity failure")
    return vocab


def windows(targets, length, seed):
    """Return source, offset and valid targets for each context, tails last."""
    import numpy as np

    names = sorted(targets)
    rng = np.random.default_rng(seed)
    sizes = [targets[n] // length for n in names]
    order = np.repeat(np.arange(len(names)), sizes)
    rng.shuffle(order)
    # Randomize offsets too, so short benchmarks cover more than a source prefix.
    tails = [i for i, n in enumerate(names) if targets[n] % length]
    order = np.concatenate((order, np.asarray(tails, dtype=int)))
    offsets = np.empty_like(order)
    valid = np.full_like(order, length)
    for src, size in enumerate(sizes):
        positions = np.flatnonzero(order == src)
        offsets[positions[:size]] = rng.permutation(size) * length
        if len(positions) > size:
            offsets[positions[-1]] = size * length
            valid[positions[-1]] = targets[names[src]] % length
    return order, offsets, valid


def batches(streams, targets, batch, length, seed):
    """Shuffle whole contexts. Adjacent windows share one input, never a target."""
    import numpy as np

    names = sorted(targets)
    order, offsets, counts = windows(targets, length, seed)
    for pos in range(0, len(order), batch):
        selected = order[pos:pos + batch]
        rows = np.zeros((len(selected), length + 1), dtype=np.int64)
        valid = []
        for i, src in enumerate(selected):
            start = offsets[pos + i]
            window = streams[names[src]][start:start + counts[pos + i] + 1]
            rows[i, :len(window)] = window
            valid.append(len(window) - 1)
        yield rows, valid
