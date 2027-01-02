# SPDX-License-Identifier: Apache-2.0
"""Offline, public-data-only MS-100M experiment. Never accepts model weights."""

import argparse
import hashlib
import itertools
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import sentencepiece as sp

sys.path[:0] = [
    str(Path(__file__).resolve().parent),
    str(Path(__file__).resolve().parents[1] / "src"),
]
import prepare_reasoning as source

from mindseed import local, pack

M = 1_000_000
WIDTH = 1024
MARK = 8192
COSMO = "60b26fe15f7276c6fb04b9115b044569c2c854d6df6b95395cde01befd2bf29b"
NUMBER = re.compile(r"\b(?:1[89]\d\d|20[0-2]\d)\b|\$[\d,.]+|\b\d+(?:\.\d+)?\s*%")



def checked(path, digest):
    if path.is_symlink() or local.file_hash(path) != digest:
        raise ValueError(f"Unexpected input: {path.name}")
    return path


def pairs(cache, out, arc, tok):
    # Matched passages: keep the same parent ID AND token budget on both sides.
    hold = source.exclusions(cache / "dev-v2.0.json", arc)
    seen = set()
    report = Counter()
    ids = hashlib.sha256()
    streams = [
        source.rows(cache / d, k, extra=extra)
        for extra, d in [(False, "reasoning"), (True, "format200")]
        for k in ("tutorial", "faq")
    ]

    def valid():
        for group in itertools.zip_longest(*streams):
            for index, row in enumerate(group):
                if row is None:
                    continue
                report["examined"] += 1
                original = row["text"].strip()
                rewrite = source.rewrite(row, "faq" if index % 2 else "tutorial")
                if not rewrite or len(original) < 350 or rewrite == original:
                    continue
                if row["id"] in seen:
                    continue
                numbers = {
                    x.strip(".,") for x in re.findall(r"\d[\d,.]*", original.replace(",", ""))
                }
                if any(
                    n.replace(",", "").strip("$.%, ") not in numbers
                    for n in NUMBER.findall(rewrite)
                ):
                    report["number_filter"] += 1
                    continue
                a, b = [
                    hashlib.sha256(" ".join(source.words(s)).encode()).digest()
                    for s in (original, rewrite)
                ]
                if (
                    a == b
                    or a in seen
                    or b in seen
                    or hold.matches(original)
                    or hold.matches(rewrite)
                ):
                    continue
                seen.update((a, b, row["id"]))
                yield row["id"], original[:5500], rewrite

    limit = 220 * M
    with (out / "original.u16").open("xb") as orig, (out / "rewrite.u16").open("xb") as book:
        for chunk in itertools.batched(valid(), 512):
            encoded = tok.encode([s for _, a, b in chunk for s in (a, b)], num_threads=5)
            for (parent, _, _), a, b in zip(chunk, encoded[::2], encoded[1::2], strict=True):
                n = min(len(a) + 2, len(b) + 2, WIDTH, limit - report["tokens"])
                if n < 100 and limit - report["tokens"] >= 100:
                    continue
                if max(x[:n].count(tok.unk_id()) for x in (a, b)) > n / 50:
                    continue
                for handle, doc in ((orig, a), (book, b)):
                    data = ([tok.bos_id()] + doc[: max(0, n - 2)] + [tok.eos_id()])[:n]
                    handle.write(np.asarray(data, dtype="<u2"))
                ids.update(f"{parent}:{n}\n".encode())
                report["tokens"] += n
                report["parents"] += 1
                if report["tokens"] == limit:
                    break
            if report["tokens"] == limit:
                break
            if report["examined"] % 40000 < 900:
                print(dict(report))
    if report["tokens"] != limit:
        raise ValueError(dict(report))
    record = dict(
        report,
        parents_sha256=ids.hexdigest(),
        original=local.file_hash(out / "original.u16"),
        rewrite=local.file_hash(out / "rewrite.u16"),
    )
    pack.atomic(out / "pairs.json", pack.canonical(record))
    print(record)


# Fictional records. Question strings and layouts are disjoint from the receipt test.
FIELDS = [
    ("deposit", "amount deposited", "deposited", "withdrawal", "amount withdrawn", "withdrawn"),
    (
        "capacity",
        "total capacity",
        "available in total",
        "occupancy",
        "number occupied",
        "occupied",
    ),
    ("received", "payment received", "already paid", "outstanding", "unpaid amount", "still due"),
    ("sent", "items sent", "shipped", "returned", "items returned", "sent back"),
    ("ordered", "order quantity", "requested", "delivered", "delivered quantity", "delivered"),
    ("prior", "previous value", "recorded earlier", "current", "latest value", "recorded now"),
    (
        "opening",
        "opening balance",
        "held at opening",
        "closing",
        "closing balance",
        "held at close",
    ),
    ("cost", "purchase cost", "spent", "revenue", "sale income", "earned"),
    ("completed", "completed count", "finished", "pending", "unfinished count", "left to do"),
    ("allocated", "budget", "allocated", "used", "actual expense", "used"),
    ("inbound", "incoming volume", "coming in", "outbound", "outgoing volume", "going out"),
    ("minimum", "lower limit", "required at minimum", "maximum", "upper limit", "allowed at most"),
]


def record_tasks(kind):
    r = random.Random(100 + ["forms", "pairs", "code"].index(kind))
    while True:
        a, b = r.sample(range(11, 9999), 2)
        index = r.randrange(len(FIELDS))
        if index in (1, 3, 4, 11):
            a, b = sorted((a, b), reverse=index != 11)
        f = FIELDS[index]
        unit = r.choice(["$", "USD ", ""]) if index in (0, 2, 6, 7, 9) else ""
        tag = r.choice("ACDMNRSW") + str(r.randrange(100, 99999))
        j = r.randrange(2)
        order = r.sample([0, 1], 2)
        if kind == "code":
            vals = r.sample(range(1, 10000), r.randint(3, 7))
            names = r.sample([g[0] for g in FIELDS] + [g[3] for g in FIELDS], len(vals))
            case = r.randrange(6)
            key = r.choice(names)
            d = dict(zip(names, vals, strict=True))
            if case < 2:
                query = f"Read field {key}." if case else f"What is the value of {key}?"
                yield [(f"[JSON] {json.dumps(d)}\nQuestion: {query}\nAnswer:", str(d[key]))]
            elif case == 2:
                yield [
                    (
                        f"[Table]\n{','.join(names)}\n{','.join(map(str, vals))}\nQuestion: Which column has value {d[key]}?\nAnswer:",
                        key,
                    )
                ]
            elif case == 3:
                yield [
                    (
                        f"SELECT {key} FROM records WHERE id = '{tag}';\nrecords:\nid | {' | '.join(names)}\n{tag} | {' | '.join(map(str, vals))}\nResult:",
                        str(d[key]),
                    )
                ]
            else:
                where = r.randrange(len(vals))
                code, result = r.choice(
                    [
                        (f"values[{where}]", vals[where]),
                        ("min(values)", min(vals)),
                        ("max(values)", max(vals)),
                        ("len(values)", len(vals)),
                        (f"sorted(values)[{where}]", sorted(vals)[where]),
                    ]
                )
                yield [(f"[Python] values = {vals}\nprint({code})\nOutput:", str(result))]
            continue
        labels = [r.choice(f[:2]), r.choice(f[3:5])]
        style = r.randrange(5)
        questions = [
            r.choice(
                [
                    f"What is the {f[3 * k + 1]}?",
                    f"How much was {f[3 * k + 2]}?",
                    f"Find the value for {labels[k]}.",
                ]
            )
            for k in range(2)
        ]

        def render(values, missing, order=order, labels=labels, unit=unit, style=style):
            keys = [i for i in order if i != missing]
            fields = [(labels[i], unit + str(values[i])) for i in keys]
            if style == 0:
                return "\n".join(f"{k.upper()} = {v}" for k, v in fields)
            if style == 1:
                return " ".join(f"The {k} was {v}." for k, v in fields)
            if style == 2:
                return " | ".join(f"{k}: {v}" for k, v in fields)
            if style == 3:
                return " ; ".join(f"{v} ({k})" for k, v in fields)
            return ", ".join(k for k, v in fields) + "\n" + ", ".join(v for k, v in fields)

        missing = j if r.random() < 0.10 else -1
        turns = []
        for k, values in enumerate([(a, b), (b, a)] if kind == "pairs" else [(a, b)]):
            if k and index in (1, 3, 4, 11):
                values = (a + 1, b) if j == 0 else (a, b - 1)
            omit = missing if not k else -1
            doc = render(values, omit)
            prefix = f"[Record {tag}{' revision' if k else ''}] {doc}"
            for target in [j, 1 - j] if kind == "forms" else [j]:
                prompt = prefix + "\nQuestion: " + questions[target] + "\nAnswer:"
                turns.append(
                    (prompt, "not stated" if omit == target else unit + str(values[target]))
                )
        yield turns


def store_tasks(tok, stream, path, budget):
    # Flag answer tokens only. Pack complete related turns together in the same context.
    seen = set()
    n = count = weighted = 0
    with path.open("xb") as file:
        for batch in itertools.batched(stream, 1024):
            parts = [s for sample in batch for turn in sample for s in turn]
            enc = iter(tok.encode(parts, num_threads=4))
            for sample in batch:
                row = []
                bad = False
                for _ in sample:
                    head, tail = next(enc), next(enc)
                    bad |= tok.unk_id() in tail or not tail
                    row.extend([tok.bos_id(), *head])
                    row.extend(t + MARK for t in tail)
                    row.append(tok.eos_id() + MARK)
                if bad or len(row) > WIDTH:
                    continue
                ids = np.asarray(row, dtype="<u2")
                key = hashlib.sha256(ids).digest()[:16]
                if key in seen:
                    continue
                seen.add(key)
                if n + len(row) > budget:
                    if budget - n < WIDTH:
                        break
                    continue
                file.write(len(row).to_bytes(2, "little"))
                file.write(ids)
                n += len(row)
                count += 1
                weighted += int(np.count_nonzero(ids >= MARK))
            if budget - n < WIDTH:
                break
    if not 0 <= budget - n < WIDTH:
        raise ValueError(f"insufficient {path}: {n} of {budget}")
    info = {"tokens": n, "examples": count, "marked": weighted, "sha256": local.file_hash(path)}
    pack.atomic(path.with_suffix(".json"), pack.canonical(info))
    print(path.name, info, flush=True)


def records(cache, out, arc, tok):
    for kind, budget in [("pairs", 90), ("forms", 80), ("code", 100)]:
        store_tasks(tok, record_tasks(kind), out / ("tasks-" + kind + ".bin"), budget * M)


def cosmo(cache):
    path = cache / "text/cosmopedia-v2.u16"
    return np.memmap(checked(path, COSMO), mode="r", dtype="<u2")


def textbook_tasks(tok, tokens, edits):
    rng = random.Random(545 if edits else 655)
    word = re.compile(r"\b[A-Za-z][A-Za-z'-]{3,}\b")
    definition = re.compile(
        r"^([A-Za-z][\w'-]*(?: [A-Za-z][\w'-]*){0,5}) (is|was|are|were|refers to|means|involves|describes) (.{18,165})[.!?]$"
    )
    fact = re.compile(r"\b(?:\d{2,4}|\d+\.\d+|[A-Z][a-z]{2,}(?: [A-Z][a-z]+){0,2})\b")
    boundaries = np.flatnonzero(tokens == tok.bos_id())

    def slices():
        for i, j in itertools.pairwise(boundaries):
            for start in range(i + 1, j - 1, 310):
                segment = tokens[start : min(start + 310, j - 1)]
                if len(segment) > 125:
                    yield segment.tolist()

    for batch in itertools.batched(slices(), 512):
        for text in tok.decode(list(batch), num_threads=3):
            sentences = [
                s.strip()
                for s in re.split(r"(?<=[.!?])\s+|\n+", text)
                if len(s) > 32 and s[-1] in ".?!" and s[0].isupper()
            ]
            if len(sentences) < 2:
                continue
            passage = " ".join(sentences)
            fields = [w for w in word.findall(passage) if passage.count(w) == 1]
            if len(fields) < 4:
                continue
            if edits:
                case = rng.randrange(4)
                sentence = rng.choice(sentences)
                key = next((w for w in fields if w in sentence), None)
                if not key:
                    continue
                if case == 0:
                    q = f"Quote the sentence containing '{key}'."
                    answer = sentence
                elif case == 1:
                    q = f"Return the sentence containing '{key}' without that word."
                    answer = " ".join(sentence.replace(key, "").split())
                elif case == 2:
                    q = f"Which word contains the letters '{key[1:]}'?"
                    if passage.count(key[1:]) != 1:
                        continue
                    answer = key
                else:
                    q = rng.choice(
                        ["Copy the final sentence exactly.", "Copy the first sentence exactly."]
                    )
                    answer = sentences[-1] if "final" in q else sentences[0]
                yield [("[Text] " + passage + "\nInstruction: " + q + "\nAnswer:", answer)]
                continue
            choices = [m for s in sentences if (m := definition.fullmatch(s))]
            if choices:
                m = rng.choice(choices)
                answer, verb, obj = m.groups()
                q = f"What {verb} {obj}?"
            else:
                candidates = [
                    (s, x)
                    for s in sentences
                    for x in fact.findall(s)
                    if not s.startswith(x) and passage.count(x) == 1
                ]
                if candidates:
                    s, answer = rng.choice(candidates)
                else:
                    answer = rng.choice(fields)
                    s = next(s for s in sentences if answer in s)
                if answer.isdigit() and len(answer) == 4 and s.count("in " + answer) == 1:
                    q = "In what year " + s.replace("in " + answer, "").rstrip(".!? ") + "?"
                else:
                    q = rng.choice(
                        [
                            "What is missing here: ",
                            "Complete the quotation: ",
                            "Fill in the blank: ",
                        ]
                    ) + s.replace(answer, "___")
            yield [("[Passage] " + passage + "\nQuestion: " + q + "\nAnswer:", answer)]


def lessons(cache, out, arc, tok):
    data = cosmo(cache)
    for edits, start, stop, name, target in [
        (False, 252, 490, "qa", 180),
        (True, 490, 600, "instructions", 80),
    ]:
        tasks = textbook_tasks(tok, data[start * M : stop * M], edits)
        store_tasks(tok, tasks, out / ("tasks-" + name + ".bin"), target * M)


def rank_files(dest, original, produce, *, expected=None, compressed=False):
    import bench_8gpu as gpu

    dest.mkdir(mode=0o700)
    for name in ("tokenizer.model", "mix.json", "heldout.u16"):
        pack.atomic(dest / name, pack.limited(original / name, 1024**2))
    seen = set()
    if expected is None:
        expected = np.minimum(gpu.GLOBAL_BATCH, gpu.BUDGET - np.arange(gpu.STEPS) * gpu.GLOBAL_BATCH)
    totals = np.zeros(len(expected), dtype=np.int64)
    hashes = []
    marked = 0
    for rank in range(8):
        ids, counts = produce(rank)
        if ids.min() < 0 or ids.max() >= 2 * MARK or counts.min() < 0 or counts.max() > WIDTH:
            raise ValueError("invalid token or count")
        totals += counts.sum(axis=1)
        path = dest / f"rank-{rank}.bin"
        if compressed:
            # The manifest commits to the decoded bytes, regardless of storage.
            digest = hashlib.sha256()
            with pack.zstd.open(path.with_suffix(".bin.zst"), "xb", level=2) as fp:
                for array in (counts, ids):
                    block = memoryview(np.ascontiguousarray(array)).cast("B")
                    digest.update(block)
                    fp.write(block)
            hashes.append(digest.hexdigest())
        else:
            with path.open("xb") as fp:
                fp.write(counts.copy())
                fp.write(ids.copy())
            hashes.append(local.file_hash(path))
        marked += int(np.count_nonzero(ids[:, :, 1:] >= MARK))
        plain = ids[:, :, 1:] % MARK
        for row, n in zip(plain.reshape(-1, WIDTH), counts.ravel(), strict=True):
            if n:
                key = hashlib.sha256(row[:n]).digest()
                if key in seen:
                    raise ValueError("repeated window")
                seen.add(key)
    if not np.array_equal(totals, expected):
        raise ValueError("wrong step counts")
    pack.atomic(dest / "ranks.json", pack.canonical(hashes))
    info = {
        "name": dest.name,
        "sha256": local.file_hash(dest / "ranks.json"),
        "targets": int(totals.sum()),
        "distinct_windows": len(seen),
        "marked": marked,
    }
    print(info, flush=True)
    return info


def control(cache, out, arc, tok):
    import bench_8gpu as gpu

    source_dir = cache / "restarts"

    def get(rank):
        return gpu.stage_cached(
            source_dir, {"root": gpu.public_root(gpu.RESTARTS)}, rank, gpu.STEPS
        )

    info = rank_files(out / gpu.READING_RUNS[0], source_dir, get)
    pack.atomic(out / "control.json", pack.canonical(info))


def task_rows(out, kind, limit):
    path = out / f"tasks-{kind}.bin"
    info = json.loads(path.with_suffix(".json").read_bytes())
    checked(path, info["sha256"])
    data = np.memmap(path, dtype="<u2", mode="r")
    offset = 0
    while offset < len(data):
        n = int(data[offset])
        if not 0 < n <= WIDTH or n + offset >= len(data):
            raise ValueError("invalid length")
        if n > limit:
            return
        yield data[offset + 1 : offset + 1 + n]
        offset += 1 + n
        limit -= n


def assemble(cache, out, arc, tok, *, hybrid):
    import bench_8gpu as gpu

    size = gpu.STEPS * gpu.GPUS * gpu.ROWS
    slots = np.zeros((size, WIDTH + 1), dtype="<u2")
    data = slots[:, 1:]
    full, tail = divmod(gpu.BUDGET, WIDTH)
    kind = "original" if hybrid else "rewrite"
    stats = Counter()
    idx = used = 0

    def put(name, ids):
        nonlocal idx, used
        if len(ids) + used > WIDTH:
            idx += 1
            used = 0
        data[idx, used : used + len(ids)] = ids
        used += len(ids)
        stats[name] += len(ids)

    # Preserve legitimate zero tokens. Fill only the unused tails with synthetic lessons.
    data.fill(65535)
    if hybrid:
        real = cache / "mixed"
        checks = json.loads(
            (Path(__file__).resolve().parents[1] / "data/wsp100/reading.json").read_bytes()
        )
        for name in ("squad", "ropes", "hotpot", "drop"):
            path = checked(real / (name + ".u16"), checks[name]["sha256"])
            for row in np.fromfile(path, "<u2").reshape(-1, WIDTH):
                put(name, row[row != 65535])
    for name, target in [
        ("qa", 180 * M - sum(stats.values())),
        ("instructions", 80 * M),
        ("pairs", 90 * M),
        ("forms", 80 * M),
        ("code", 100 * M),
    ]:
        for ids in task_rows(out, name, target):
            put(name, ids)
        if not 0 <= target - stats[name] < WIDTH:
            raise ValueError(f"short task source {name}")
    books = cosmo(cache)
    offset = 0
    for start in range(0, idx + 1, 4096):
        block = data[start : min(start + 4096, idx + 1)]
        gap = block == 65535
        count = int(gap.sum())
        block[gap] = books[offset : offset + count]
        offset += count
    audit = json.loads((out / "pairs.json").read_bytes())
    prose = np.fromfile(checked(out / (kind + ".u16"), audit[kind]), "<u2")
    if len(prose) != 220 * M:
        raise ValueError("wrong size for paired source")
    stats[kind] = len(prose)
    need = gpu.BUDGET - sum(stats.values())
    if not offset <= need < 252 * M:
        raise ValueError("overfull task rows")
    stream = np.concatenate((books[offset:need], prose))
    end = (full - idx - 1) * WIDTH
    data[idx + 1 : full] = stream[:end].reshape(-1, WIDTH)
    data[full, :tail] = stream[end:]
    data[full, tail:] = 0
    data[full + 1 :] = 0
    stats["cosmopedia"] = need
    if sum(stats.values()) != gpu.BUDGET:
        raise ValueError("source budget")
    reserve = iter(books[need : need + M // WIDTH * WIDTH].reshape(-1, WIDTH))
    replaced = 0
    for row in data[idx + 1 : idx + 1 + (need - offset) // WIDTH]:
        if len(set(row[:32])) <= 8 and len(set(row)) <= 8:
            row[:] = next(reserve)
            replaced += 1
    slots[1 : full + 1, 0] = data[:full, -1]
    counts = (
        np.clip(gpu.BUDGET - np.arange(size) * WIDTH, 0, WIDTH)
        .astype("<i4")
        .reshape(gpu.STEPS, 8, gpu.ROWS)
    )
    order = np.arange(size)
    np.random.default_rng(1729).shuffle(order[:full])

    def get(rank):
        return slots[order.reshape(gpu.STEPS, 8, gpu.ROWS)[:, rank]], counts[:, rank]

    dest = out / gpu.READING_RUNS[1 if hybrid else 2]
    print(dest.name, dict(stats), flush=True)
    info = rank_files(dest, cache / "restarts", get)
    info.update(sources=dict(stats), low_diversity_replacements=replaced)
    pack.atomic(out / (kind + ".json"), pack.canonical(info))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step")
    for name in ("cache", "out", "arc"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()

    tok = sp.SentencePieceProcessor(model_file=str(args.cache / "ms-50m-1b/tokenizer.model"))
    if tok.get_piece_size() != MARK:
        raise ValueError("wrong vocabulary")
    from functools import partial

    actions = {
        "pairs": pairs,
        "records": records,
        "lessons": lessons,
        "control": control,
        "hybrid": partial(assemble, hybrid=True),
        "book": partial(assemble, hybrid=False),
    }
    actions[args.step](args.cache, args.out, args.arc, tok)


if __name__ == "__main__":
    os.umask(0o077)
    main()
