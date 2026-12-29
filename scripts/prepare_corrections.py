# SPDX-License-Identifier: Apache-2.0
"""Insert distinct, complete edit records into fresh text and shuffle each 1B half."""

import argparse
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import corrections as c
import prepare_editor as p
from export_edit_data import export
from fresh_text import BUDGET

from mindseed import local, pack

gpu = p.trials.gpu
SIZE = 15_000_000


def prepare(args):
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    tok = p.sft.tokenizer(args.original / "tokenizer.model")
    holdout = p.base.exclusions(args.dev, args.arc)
    unique = set()
    records = {}

    def stream():
        for batch in itertools.batched(c.examples("train"), 512):
            demo = [(r.prompt, r.answer, None) for r in batch]
            for r, ids in zip(batch, p.base.demonstrations(tok, demo), strict=True):
                if len(ids) > p.WIDTH or ids[-1] != tok.eos_id() or tok.unk_id() in ids:
                    raise ValueError("unrepresentable correction")
                if r.text in unique or holdout.matches(r.text):
                    continue
                unique.add(r.text)
                records[id(ids)] = r
                yield ids

    source = stream()
    reports = []
    for half in range(2):
        selected = p.fit_calls(source, SIZE)
        examples = [records[id(d)] for d in selected]
        archive = export(
            args.output,
            f"corrections-{half + 1}",
            ({"prompt": r.prompt, "answer": r.answer} for r in examples),
        )
        groups = p.trials.reader.group(selected)
        data = np.full((len(groups), p.WIDTH), 65535, dtype="<u2")
        for row, items in zip(data, groups, strict=True):
            ids = np.concatenate(items)
            row[: len(ids)] = ids
        if (data != 65535).sum() != SIZE:
            raise ValueError("wrong budget")
        path = args.output / f"edits-{half + 1}.u16"
        data.tofile(path)
        reports.append(
            {
                "archive": archive,
                "positive": sum(not r.abstain for r in examples),
                "entities": len({r.entity for r in examples}),
                "windows": len(groups),
                "sha256": local.file_hash(path),
                "targets": SIZE,
            }
        )
        print(reports[-1], flush=True)
        del selected, groups, examples
    pack.atomic(args.output / "corrections.json", pack.canonical(reports))


def assemble(args, *, overlay=None):
    folder = args.output
    if overlay is None:
        reports = json.loads((folder / "corrections.json").read_bytes())
    else:
        reports = overlay
    reserve = args.text / "reserve.u16"
    replacements = iter(np.fromfile(reserve, "<u2").reshape(-1, p.WIDTH))
    replaced = []
    streams = {}
    audit = json.loads((args.text / "text.json").read_bytes())
    for kind, n in BUDGET.items():
        path = args.text / (kind + ".u16")
        if path.stat().st_size != n * 2 or local.file_hash(path) != audit["tokens"][kind]:
            raise ValueError("text digest")
        streams[kind] = np.memmap(path, dtype="<u2", mode="r").reshape(2, -1)
    if sum(BUDGET.values()) // 2 + SIZE != gpu.BUDGET:
        raise ValueError("target budget mismatch")
    for name in ("mix.json", "heldout.u16", "tokenizer.model"):
        pack.atomic(folder / name, pack.limited(args.original / name, 1024**2))
    rows = gpu.STEPS * gpu.GPUS * gpu.ROWS
    width = p.WIDTH
    full, tail = divmod(gpu.BUDGET, width)
    counts = np.zeros(rows, dtype="<i4")
    counts[:full] = width
    counts[full] = tail
    maps = []
    for rank in range(gpu.GPUS):
        dest = folder / f"rank-{rank}.bin"
        cnt = counts.reshape(gpu.STEPS, gpu.GPUS, gpu.ROWS)[:, rank].copy()
        with dest.open("xb") as out:
            out.write(cnt)
            out.write(cnt)
            out.truncate(2 * cnt.nbytes + 2 * cnt.size * (width + 1) * 2)
        maps.append(
            np.memmap(
                dest,
                mode="r+",
                offset=2 * cnt.nbytes,
                dtype="<u2",
                shape=(2, gpu.STEPS, gpu.ROWS, width + 1),
            )
        )
    for half in range(2):
        path = folder / f"edits-{half + 1}.u16"
        if local.file_hash(path) != reports[half]["sha256"]:
            raise ValueError("edit digest")
        edits = np.fromfile(path, "<u2").reshape(-1, width)
        slots = np.zeros((rows, width + 1), dtype="<u2")
        data = slots[:, 1:]
        data[: len(edits)] = edits
        mask = edits == 65535
        gap = int(mask.sum())
        overlay_tokens = int(np.count_nonzero(~mask))
        if overlay_tokens != (SIZE if overlay is None else reports[half]["targets"]):
            raise ValueError("invalid overlay")
        # Larger overlays displace ordinary web targets, not textbooks.
        omit = overlay_tokens - SIZE
        web = len(streams["fineweb-edu-dedup"][half]) - omit
        if omit < 0 or web <= 0:
            raise ValueError("invalid replacement size")
        stream = np.concatenate(
            [streams["fineweb-edu-dedup"][half, :web], streams["cosmopedia-v2"][half]]
        )
        data[: len(edits)][mask] = stream[:gap]
        end = gap + (full - len(edits)) * width
        data[len(edits) : full] = stream[gap:end].reshape(-1, width)
        data[full, :tail] = stream[end:]
        # A few otherwise distinct Cosmopedia documents collapse to long
        # runs of punctuation. Replace entire low-diversity training windows.
        cosmo = len(edits) + (web - gap + width - 1) // width
        count = 0
        for row in data[cosmo:full]:
            if len(set(row[:32])) <= 8 and len(set(row)) <= 8:
                row[:] = next(replacements)
                count += 1
        replaced.append(count)
        slots[1 : full + 1, 0] = data[:full, -1]
        if (
            slots.max() >= gpu.VOCAB * (2 if overlay is not None else 1)
            or int(counts.sum()) != gpu.BUDGET
        ):
            raise ValueError("invalid tokens")
        order = np.arange(rows)
        np.random.default_rng(1729 + half).shuffle(order[:full])
        for rank, out in enumerate(maps):
            indices = order.reshape(gpu.STEPS, gpu.GPUS, gpu.ROWS)[:, rank]
            for i in range(0, gpu.STEPS, 128):
                out[half, i : i + 128] = slots[indices[i : i + 128]]
            out.flush()
        del slots, data, stream
    pins = pack.canonical([local.file_hash(folder / f"rank-{r}.bin") for r in range(gpu.GPUS)])
    pack.atomic(
        folder / "replacements.json",
        pack.canonical(
            {
                "reserve_sha256": local.file_hash(reserve),
                "windows_per_half": replaced,
            }
        ),
    )
    pack.atomic(folder / "ranks.json", pins)
    print("2B pin", pack.digest(pins))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "assemble"])
    for arg in ("original", "dev", "arc", "text", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    (prepare if args.mode == "prepare" else assemble)(args)
