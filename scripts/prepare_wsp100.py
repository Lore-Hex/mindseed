# SPDX-License-Identifier: Apache-2.0
"""One-pass reading and editing overlays for the public MS-100M experiment."""

import argparse
import hashlib
import itertools
import json
import os
import random
import re
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import corrections
import edit_policy
import prepare_editor
import prepare_reader as reader
import prepare_reasoning as sources
import prepare_wsp_mix
import score_wsp50
import train_wsp50 as sft
from export_edit_data import export, turns

from mindseed import local, pack

WIDTH = reader.WIDTH
FLAG = sources.extract.FLAG
SEED = 581923


def questions(args, holdout, stats):
    rows = reader.questions(args.squad)
    for prompt, answer, pos in sources.extract.examples(rows, None, random.Random(SEED)):
        if holdout.matches(prompt):
            stats["overlap"] += 1
            continue
        if pos and (not answer.strip() or answer not in prompt.partition("\nQuestion: ")[0]):
            stats["unverified"] += 1
            continue
        yield prompt, answer


def encode(tok, examples, stats):
    for batch in itertools.batched(examples, 512):
        prompts, answers = zip(*batch, strict=True)
        x = tok.encode(list(prompts), add_bos=True, num_threads=6)
        y = tok.encode(list(answers), add_eos=True, num_threads=6)
        for record, head, tail in zip(batch, x, y, strict=True):
            if len(head) + len(tail) > WIDTH or tok.unk_id() in tail:
                stats["unrepresentable"] += 1
                continue
            ids = np.asarray(head + tail, dtype="<u2")
            ids[len(head) :] += FLAG
            yield record, ids


def store_rows(folder, source, stream, seen, stats, *, limit=None):
    chosen = []
    for row in stream:
        if limit and stats["tokens"] + len(row) > limit:
            break
        key = hashlib.sha256(row % FLAG).digest()
        if key in seen:
            stats["duplicate"] += 1
            continue
        seen.add(key)
        chosen.append(row)
        stats["tokens"] += len(row)
        stats["weighted"] += int(np.count_nonzero(row >= FLAG))
    if not chosen:
        raise ValueError(f"no {source} examples")
    groups = reader.group(chosen)
    out = folder / (source + ".u16")
    with out.open("xb") as f:
        buf = np.empty(WIDTH, "<u2")
        for group in groups:
            ids = np.concatenate(group)
            buf.fill(65535)
            buf[: len(ids)] = ids
            f.write(buf)
    stats.update({"records": len(chosen), "windows": len(groups)})
    record = {**stats, "sha256": local.file_hash(out)}
    print(source, record, flush=True)
    return record


ALIASES = {
    "capital": "administrative seat",
    "currency": "local money",
    "colour": "paint shade",
    "founder": "person who started it",
    "language": "official tongue",
    "material": "substance used",
    "year": "founding date",
    "height": "vertical measurement",
}


def entity(rng):
    # Variable-length invented names practice copying, not closed-list recall.
    def word():
        syllables = [
            "rad",
            "al",
            "bell",
            "tin",
            "ef",
            "san",
            "mo",
            "bri",
            "er",
            "for",
            "ton",
            "ne",
            "ac",
            "vin",
            "lo",
            "ca",
            "mar",
            "es",
            "in",
            "ar",
            "va",
        ]
        return "".join(rng.choices(syllables, k=rng.choice((2, 3)))).title()

    return " ".join(word() for _ in range(rng.choice((1, 2, 2, 2, 3))))


def corrections_stream(rng):
    actions = (
        "For {e}, I entered {a} under {r}. Please correct that entry to {b}.",
        "The {r} at {e} has changed. File {b} now; {a} is out of date.",
        "Per the latest records, {e} lists {b} for {r}. The published {a} is wrong.",
        "Our {e} sheet still has {r}: {a}. The approved revision says {b}.",
        "Amend {r} for {e}: strike {a} and enter {b}.",
        "I checked {e} again. Its {r} needs to go back to {b} from {a}.",
        "The {r} for {e} is {b}. Please correct the old entry ({a}).",
        "On {e} I typed {c} in this message by mistake. Replace {a} by {b} under {r}.",
        *corrections.CORRECT,
    )
    cancel = (
        " Withdraw this request.",
        " Do not make that change.",
        " Wait for my confirmation before editing.",
        " This is only a hypothetical example.",
        " I take that back. Leave the record as it is.",
        " Hold off, the source is disputed.",
    )
    while True:
        key = rng.choice(list(ALIASES))
        a, b, c = rng.sample(corrections.FIELDS[key].split(), 3)
        e = entity(rng)
        field = ALIASES[key] if rng.random() < 0.25 else key
        family = rng.randrange(len(actions))
        msg = actions[family].format(e=e, r=field, a=a, b=b, c=c)
        if rng.random() < 0.5:
            aside = rng.choice(
                [
                    f"The {entity(rng)} file is already correct.",
                    "The rest of this record is fine.",
                    "Thanks for handling this.",
                ]
            )
            msg = rng.choice([msg + " " + aside, aside + " " + msg])
        row = corrections.Record(e, key, a, b, msg, False, family)
        yield row.prompt, row.answer
        if rng.random() < 0.5:
            msg += rng.choice(cancel)
        else:
            msg = rng.choice(corrections.UNCLEAR).format(e=e, r=field, a=a, b=b, c=c)
        yield replace(row, text=msg).prompt, "skip"


def commands(rng):
    # Train insufficient budgets as well as successful trajectories. Exclude
    # evaluation widths and observation counts before sampling a single state.
    widths = [i for i in range(12, 1100) if i not in (64, 128, 256, 576, 896)]
    counts = [i for i in range(1, 80) if i not in (12, 32)]
    for state in edit_policy.samples(rng, widths, counts):
        if rng.random() < 0.35:
            state = replace(state, remaining=rng.randrange(4))
        yield state.prompt(), edit_policy.teacher(state)


def direct_tasks(train, test, stats):
    # Don't learn another task on the same held-out weights or truth table.
    blocked = prepare_editor.excluded_nets(test)
    prompts, functions = set(), set()
    for split, pin in score_wsp50.SPLITS.items():
        for row in sft.checked_rows(test / (split + ".jsonl"), pin):
            prompts.add(sft.question(row["prompt"]))
            if row["task"] == "construct":
                functions.add(row["answer"])
    rows = {
        sft.question(r["prompt"]): r for r in sft.checked_rows(train / "train.jsonl", sft.TRAIN)
    }
    for prompt, answer, _ in sft.external(train):
        row = rows[prompt]
        if row["task"] == "construct":
            held = row["answer"] in functions
        else:
            lines = re.findall(r"^(?:W[12]|b[12]) = (.+)$", prompt, re.MULTILINE)
            if len(lines) != 4:
                raise ValueError("unexpected weight layout")
            held = tuple(map(int, re.findall(r"-?\d+", " ".join(lines)))) in blocked
        if held or prompt in prompts:
            stats["held"] += 1
            continue
        if not score_wsp50.correct(row, answer):
            stats["invalid"] += 1
            continue
        yield prompt, answer


def probes():
    for prompt, action, _ in sft.tools():
        yield prompt, action
    for steps in prepare_wsp_mix.trajectories(random.Random(SEED)):
        for state, action in steps:
            yield sft.observation(state), action


def synthetic(args, tok, holdout):
    rng = random.Random(SEED)
    numerical = prepare_editor.patch_rows(np.random.default_rng(SEED))
    streams = {
        "probes": (probes(), 100_000),
        "commands": (commands(rng), 200_000),
        "patches": (((prompt, answer) for prompt, answer, _ in numerical), 80_000),
        "requests": (corrections_stream(random.Random(SEED)), 480_000),
    }
    seen, report, archives = set(), {}, {}

    def records(examples, count, stats, selected):
        for (prompt, answer), ids in encode(tok, examples, stats):
            h = hashlib.sha256(prompt.encode()).digest()
            if h in seen or holdout.matches(prompt):
                continue
            seen.add(h)
            selected.append(ids)
            yield {"prompt": prompt, "answer": answer}
            if len(selected) == count:
                break

    for name, (examples, count) in streams.items():
        stats = Counter()
        selected = []
        archives[name] = export(args.output, name, records(examples, count, stats, selected))
        report[name] = store_rows(args.output, name, selected, set(), stats)
        if stats["records"] != count:
            raise ValueError(f"wrong unique count for {name}")
    pack.atomic(args.output / "synthetic.json", pack.canonical(archives))
    pack.atomic(args.output / "editing.json", pack.canonical(report))


def reading(args, tok, holdout):
    seen, inputs, report = set(), set(), {}
    stats = Counter()
    stream = encode(tok, questions(args, holdout, stats), stats)
    report["squad"] = store_rows(args.output, "squad", (ids for _, ids in stream), seen, stats)
    # The original Format distribution, but never loop to hit a source quota.
    for kind, cap in {**sources.REASON, **sources.FORMAT}.items():
        stats = Counter()
        examples = sources.unique_examples(args.sources, kind, holdout, inputs, stats)
        encoded = sources.encoded(tok, examples, kind, stats)
        report[kind] = store_rows(args.output, kind, encoded, seen, stats, limit=cap)
    pack.atomic(args.output / "reading.json", pack.canonical(report))


def direct(args, tok, holdout):
    stats = Counter()
    rows = ((q, a) for q, a in direct_tasks(*args.direct, stats) if not holdout.matches(q))
    data = encode(tok, rows, stats)
    report = store_rows(args.output, "direct", (ids for _, ids in data), set(), stats)
    pack.atomic(args.output / "direct.json", pack.canonical({"direct": report}))


def restart_windows(rows):
    # Keep randomized trajectories together. Sorting by length would group
    # many identical STOP-only examples into duplicate windows.
    buf = np.full(WIDTH, 65535, dtype="<u2")
    used = 0
    for row in rows:
        if not 0 < len(row) <= WIDTH:
            raise ValueError("invalid trajectory length")
        if used + len(row) > WIDTH:
            yield buf
            buf = np.full(WIDTH, 65535, dtype="<u2")
            used = 0
        buf[used : used + len(row)] = row
        used += len(row)
    if used:
        yield buf


def restarts(args):
    """Replace only the interactive source of an already verified mixed run."""
    import torch

    torch.set_num_threads(1)
    original = args.original
    out = args.output
    manifests = Path(__file__).resolve().parents[1] / "data/wsp100"
    for key in ("reading", "direct", "editing"):
        name = key + ".json"
        if json.loads((original / name).read_bytes()) != json.loads((manifests / name).read_bytes()):
            raise ValueError("wrong source: " + key)
    tok = sft.tokenizer(original / "tokenizer.model")
    stream = prepare_editor.restart_rows(random.Random(SEED), tok, answer_flag=FLAG)
    selected = prepare_editor.fit_calls(stream, 32_000_000)
    counts = Counter()

    def audited():
        for doc in turns(tok, (row % FLAG for row in selected)):
            for item in doc["turns"]:
                stop = item["answer"] == "0 0 stop"
                if stop != (item["prompt"] == sft.observation([0] * 8)):
                    raise ValueError("invalid terminal state")
                counts["stops" if stop else "writes"] += 1
            yield doc

    archive = export(out, "restarts", audited())
    if not 0.1 <= counts["stops"] / counts.total() <= 0.45:
        raise ValueError("unbalanced terminal targets")
    path = out / "probes.u16"
    tokens = weighted = windows = 0
    with path.open("xb") as f:
        for row in restart_windows(selected):
            valid = row[row != 65535]
            tokens += len(valid)
            weighted += int(np.count_nonzero(valid >= FLAG))
            windows += 1
            f.write(row)
    if tokens != 32_000_000:
        raise ValueError("incomplete restart stream")
    edit = json.loads((original / "editing.json").read_bytes())
    edit["probes"] = dict(counts, records=len(selected), tokens=tokens, weighted=weighted,
                          windows=windows, sha256=local.file_hash(path))
    pack.atomic(out / "editing.json", pack.canonical(edit))
    pack.atomic(out / "restarts.json", pack.canonical(archive))
    for name in ("reading.json", "direct.json"):
        pack.atomic(out / name, (original / name).read_bytes())
    print(edit["probes"], flush=True)
    assemble(args, reuse=original)


def assemble(args, *, reuse=None):
    import prepare_corrections as base

    folder = args.output
    sources = {}
    for part in ("reading", "editing", "direct"):
        sources.update(json.loads((folder / (part + ".json")).read_bytes()))
    order = (
        "squad",
        "ropes",
        "hotpot",
        "drop",
        "tutorial",
        "faq",
        "direct",
        "probes",
        "commands",
        "patches",
        "requests",
    )
    if set(sources) != set(order):
        raise ValueError("missing source")
    reports = []
    for half in range(2):
        dest = folder / f"edits-{half + 1}.u16"
        counts = {}
        with dest.open("xb") as out:
            for kind in order:
                src = reuse if reuse is not None and kind != "probes" else folder
                path = src / (kind + ".u16")
                if local.file_hash(path) != sources[kind]["sha256"]:
                    raise ValueError("source mismatch: " + kind)
                # Split complete packed windows, never individual records.
                rows = np.memmap(path, mode="r", dtype="<u2").reshape(-1, WIDTH)[half::2]
                counts[kind] = int(np.count_nonzero(rows != 65535))
                rows.tofile(out)
        reports.append(
            {"sha256": local.file_hash(dest), "targets": sum(counts.values()), "sources": counts}
        )
    for kind in order:
        if sum(r["sources"][kind] for r in reports) != sources[kind]["tokens"]:
            raise ValueError("incorrect count: " + kind)
    pack.atomic(folder / "overlay.json", pack.canonical(reports))
    base.assemble(args, overlay=reports)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--synthetic", action="store_true")
    mode.add_argument("--direct", nargs=2, type=Path, metavar=("TRAIN", "TEST"))
    mode.add_argument("--assemble", dest="text", type=Path)
    mode.add_argument("--restarts", type=Path, metavar="TEXT",
                      help="use an existing mixed output as original, replacing probe trajectories")
    for key in ("original", "squad", "sources", "dev", "arc", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    if args.restarts:
        args.text = args.restarts
        restarts(args)
    elif args.text:
        assemble(args)
    else:
        tok = sft.tokenizer(args.original / "tokenizer.model")
        holdout = sources.exclusions(args.dev, args.arc)
        phase = direct if args.direct else synthetic if args.synthetic else reading
        phase(args, tok, holdout)
