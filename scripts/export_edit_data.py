# SPDX-License-Identifier: Apache-2.0
"""Rebuild original synthetic editor data; never export the mixed training files."""

import argparse
import gzip
import hashlib
import itertools
import json
import random
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import edit_policy
import prepare_editor as editor
import prepare_wsp_mix as base
from prepare_wsp_mix import WIDTH, sft, trials, wsp


def export(out, name, rows):
    """One line per selected record, with multiplicity and pre-pack order preserved."""
    path = out / (name + ".jsonl.gz")
    count = 0
    with (
        path.open("xb") as stream,
        gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0, compresslevel=6) as gz,
    ):
        for row in rows:
            gz.write((json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode())
            count += 1
    if not count:
        raise ValueError("empty export")
    print(path.name, count, flush=True)
    return {"rows": count, "sha256": digest(path), "bytes": path.stat().st_size}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def worked_docs(args, tok, holdout, rng, tables):
    """Preserve the external stream for RNG/packing only. Retain our own table bits."""
    stats = Counter()
    source = base.worked(args, holdout, rng, stats)

    def marked():
        for row in source:
            yield row, bool(stats["generated"])

    for batch in itertools.batched(marked(), 512):
        encoded = sft.encode(tok, [row for row, _ in batch])
        for ((prompt, answer, _), generated), (p, a) in zip(batch, encoded, strict=True):
            ids = np.asarray(p + a, dtype="<u2")
            if generated:
                bits = re.search(r": ([TF]{16})\n", prompt)[1]
                if answer != base.construct(bits) or len(ids) > WIDTH:
                    raise ValueError("unverified construction")
                tables[ids.tobytes()] = bits
            for start in range(0, len(ids), WIDTH):
                yield ids[start : start + WIDTH]


def paired(tok, source, budget, fit=base.fit):
    """Recover raw prompt/answer strings for the exact records retained by the budget fitter."""
    rows = {}

    def encoded():
        for batch in itertools.batched(source, 512):
            for item, ids in zip(batch, base.demonstrations(tok, batch), strict=True):
                if len(ids) > WIDTH or ids[0] != tok.bos_id() or ids[-1] != tok.eos_id():
                    raise ValueError("split demonstration")
                rows[id(ids)] = item
                yield ids

    selected = fit(encoded(), budget)
    records = (
        {"prompt": p, "answer": a, **({"check": c} if c else {})}
        for p, a, c in (rows[id(ids)] for ids in selected)
    )
    return selected, records


def turns(tok, selected):
    """Split packed short trajectories, checking the text round-trips to the original tokens."""
    for batch in itertools.batched(selected, 512):
        indices = []
        parts = []
        for doc in batch:
            start = len(parts)
            if doc[0] != tok.bos_id() or doc[-1] != tok.eos_id():
                raise ValueError("incomplete trajectory")
            parts.extend(np.split(doc, np.flatnonzero(doc == tok.bos_id())[1:]))
            indices.append((start, len(parts)))
        examples = []
        for text in tok.decode([part.tolist() for part in parts]):
            prefix, sep, action = text.partition("Mixed coefficients and action: ")
            if not sep or not prefix.startswith("ReLU probe errors: "):
                raise ValueError("unexpected action template")
            examples.append((prefix + sep.rstrip(), action, None))
        for old, new in zip(parts, base.demonstrations(tok, examples), strict=True):
            if not np.array_equal(old, new):
                raise ValueError("action text failed round trip")
        for start, end in indices:
            yield {"turns": [{"prompt": p, "answer": a} for p, a, _ in examples[start:end]]}


def verify(args, recipe, selected, rng, offset, schedule):
    """Check only overlay positions against fully hashed ranks. Never emit web fill or QA."""
    qa, _, targets, plan = schedule
    groups = trials.reader.group(selected)
    rng.shuffle(groups)
    if sum(len(d) for d in selected) != 50_000_000:
        raise ValueError("wrong overlay size")
    _, slots = base.placements(
        plan, sorted(targets), (qa != 65535).sum(axis=1), offset, len(groups), extend=True
    )
    gpu = trials.gpu
    step, col = divmod(np.sort(slots), gpu.ROWS * gpu.GPUS)
    for rank in range(gpu.GPUS):
        data, counts = gpu.stage_cached(
            args.ranks / recipe, {"root": gpu.public_root(recipe)}, rank, gpu.STEPS
        )
        for i in np.flatnonzero(col // gpu.ROWS == rank):
            pos = step[i], col[i] % gpu.ROWS
            expected = np.concatenate(groups[i])
            if counts[pos] != WIDTH or not np.array_equal(
                data[pos][1 : 1 + len(expected)], expected
            ):
                raise ValueError(f"overlay mismatch in {recipe} rank {rank} group {i}")
    print("Exact overlay verified:", recipe, len(groups), flush=True)


def build(args, out):
    torch.set_num_threads(1)
    tok = sft.tokenizer(args.ranks / "format-tools" / "tokenizer.model")
    holdout = base.exclusions(args.dev, args.arc)
    schedule = trials.schedule(args.books, args.qa)
    manifest = {}
    # Replay the external stream to reproduce the RNG state. Do not publish its strings.
    rng = random.Random(282)
    tables = {}
    worked = base.fit(worked_docs(args, tok, holdout, rng, tables), base.WORKED)
    tools = base.fit(base.tools(tok, rng, Counter()), base.TOOLS)
    verify(args, "format-wsp", worked + tools, rng, 97744, schedule)
    manifest["constructions"] = export(
        out,
        "constructions",
        ({"truth_table": bits} for ids in worked if (bits := tables.get(ids.tobytes()))),
    )
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        path = Path(scratch) / "transitions.jsonl"
        wsp.export_data(path, *wsp.teacher(wsp.problems()[0]))
        with path.open(encoding="utf-8") as stream:
            manifest["transitions"] = export(out, "transitions", map(json.loads, stream))
    manifest["trajectories"] = export(out, "trajectories", turns(tok, tools))
    del worked, tools

    rng = np.random.default_rng(editor.SEED)
    repairs, records = paired(
        tok, editor.repairs(rng, holdout, editor.excluded_nets(args.test)), 16_000_000
    )
    manifest["repairs"] = export(out, "repairs", records)
    restarts = base.fit(editor.restart_rows(random.Random(editor.SEED), tok), 16_000_000)
    manifest["restarts"] = export(out, "restarts", turns(tok, restarts))
    shared = repairs + restarts
    for recipe, name, source, fitter in [
        ("format-editor", "readout", editor.patch_rows(rng), base.fit),
        ("format-tools", "commands", edit_policy.demonstrations(58391), editor.fit_calls),
    ]:
        data, records = paired(tok, source, 18_000_000, fitter)
        verify(
            args,
            recipe,
            shared + data,
            random.Random(editor.SEED),
            97744 + editor.FIRST_WINDOWS,
            schedule,
        )
        manifest[name] = export(out, name, records)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("ranks", "books", "qa", "train", "test", "dev", "arc", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a new output directory")
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        out = Path(tmp) / "verified"
        out.mkdir()
        manifest = build(args, out)
        (out / "synthetic.json").write_text(json.dumps(manifest, indent=2) + "\n")
        out.rename(args.output)
