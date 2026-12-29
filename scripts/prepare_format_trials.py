# SPDX-License-Identifier: Apache-2.0
"""Public Format trials: replace web targets or regroup existing reading examples."""
import argparse
import gzip
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from itertools import batched, combinations, pairwise
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_8gpu as gpu
import bench_reader as bench
import prepare_reasoning as prep
from prepare_reasoning import WIDTH, extract, reader

from mindseed import local, mix, pack

# common-pile/<name> on Hugging Face; local pinned archives only.
SOURCES = {
    "pressbooks_filtered": [
        "1a1d3b50d77f834370f8eb4c0d174668dd1676bb",
        "pressbooks-0000.json.gz",
        191725499,
        "dd251acfa9b535a0aadeb7f61743a61934a1783bd1bdac947d4d136781b22d22"
    ],
    "oercommons": [
        "9b3305165b01bec541b6a6baaba2b5b8566dfe29",
        "00000_oercommons.json.gz",
        31034107,
        "6582d00a93ffcddad76beace4866e42ff9f1c5bc1f3985cc8f117d51271027b8"
    ],
    "libretexts": [
        "d4ce4b1edf95888b24992db3bbb2ae8e2bf6c22f",
        "00000_libretext.json.gz",
        163702378,
        "eee45504dab26b692653943a8528ead0d0361bce3b5255ed07b69da3fbd3c984"
    ]
}
TARGETS = 40_000_000
SCIENCE = re.compile(
    r"\b(?:physics|astronom\w+|geolog\w+|chemistr\w+|biolog\w+|earth science|"
    r"ecosystems?|climate|ecolog\w+|energy|electri\w+|mass|molecul\w+|species|"
    r"planets?|gravity|electrons?|velocity|atoms?|mineral\w+|cells?|nutrients?|"
    r"magnet\w+|genetics|evolution|optics|forces?|equilibrium|photosynthesis|"
    r"pressure|temperature|waves?|water cycle|acceleration|solar|matter|motion|"
    r"ratio|equations?|geometry|algebra|statistic\w+|probability|friction|"
    r"sediment\w*|crust|tectonic\w*|volcan\w+|organisms?|ocean\w*|"
    r"rivers?|erosion|precipitation|roots?|plants?|soil|magnetic|conservation|"
    r"heat|light|gases?|density|orbit\w*|rotation|clouds?|"
    r"tides?|wavelength|radiation|weather|variables?|fractions?|polygons?)\b", re.IGNORECASE)
EXPLAIN = re.compile(r"\b(?:because|therefore|causes?|results? in|for example|"
                     r"in other words|due to|leads? to|means that|defined as|thus|"
                     r"as a result|for instance|we can|in contrast|is called|is known as|"
                     r"is a measure|depends on|is the process|consequently|increases?|"
                     r"decreases?|is equal to|is proportional to|explains?|in order to)\b", re.IGNORECASE)
SKIP = re.compile(r"answer key|navigation|click here|all rights reserved|^references$|"
                  r"^copyright|^exercises?$|^solutions?$|^table of contents|https?://", re.IGNORECASE)


def paragraphs(text):
    for line in text.splitlines():
        line = " ".join(line.split())
        if (len(line) >= 70 and not SKIP.search(line) and line.count("\\") < 10
                and sum(c.isalpha() for c in line) > 0.56 * len(line)):
            yield from re.split(r"(?<=[.?!]) +(?=[A-Z])", line)


def sections(text):
    section = []
    size = 0
    for sentence in paragraphs(text):
        if len(sentence) > 2100:
            continue
        if size + len(sentence) > 2300:
            yield " ".join(section)
            section = []
            size = 0
        section.append(sentence)
        size += len(sentence) + 1
    if section:
        yield " ".join(section)


def lessons(folder, holdout, stats):
    seen = set()
    for kind, (_, name, size, pin) in SOURCES.items():
        path = folder / name
        if path.is_symlink() or path.stat().st_size != size or local.file_hash(path) != pin:
            raise ValueError("wrong archive: " + name)
        with gzip.open(path, "rb") as source:
            for line in source:
                item = json.loads(line)
                meta, text = item["metadata"], item["text"]
                license = meta.get("license", "")
                if not (license == "Public Domain" or "/publicdomain/zero/" in license
                        or re.fullmatch(r"Creative Commons - Attribution - https://creativecommons\.org/licenses/by/[34]\.0/", license)):
                    continue
                if not meta.get("url") or (not meta.get("author") and "/licenses/by/" in license):
                    continue
                if not SCIENCE.search(str(meta.get("url")) + " " + str(meta.get("title")) + " " + text[:1800]):
                    continue
                for chunk in sections(text):
                    if len(chunk) < 500 or not EXPLAIN.search(chunk) or not SCIENCE.search(chunk):
                        continue
                    digest = hashlib.sha256(" ".join(prep.words(chunk)).encode()).hexdigest()
                    if digest in seen:
                        stats["duplicates"] += 1
                        continue
                    seen.add(digest)
                    if holdout.matches(chunk):
                        stats["holdout"] += 1
                        continue
                    stats[kind] += 1
                    yield chunk, {"source": kind, "id": item["id"], "sha256": digest, "metadata": meta}


def science(tok, args):
    stats = Counter()
    records = list(lessons(args.archives, prep.exclusions(args.dev, args.arc), stats))
    print("accepted", len(records), stats, flush=True)
    random.Random(42).shuffle(records)
    sources = {}

    def stream():
        for batch in batched(records, 512):
            labels = tok.encode([r[0] for r in batch], add_bos=True, add_eos=True, num_threads=4)
            for ids, (_, meta) in zip(labels, batch, strict=True):
                if len(ids) <= WIDTH:
                    row = np.asarray(ids, dtype="<u2")
                    sources[id(row)] = meta
                    yield row

    chosen = prep.select(stream(), TARGETS, stats, 1)
    groups = reader.group(chosen)
    counts = Counter()
    with (args.output / "provenance.jsonl").open("x") as f:
        for group in groups:
            for ids in group:
                record = sources[id(ids)]
                counts[record["source"]] += len(ids)
                print(json.dumps(dict(record, tokens=len(ids))), file=f)
    print("science targets", counts, stats, flush=True)
    return groups


def schedule(books, qa):
    spec = json.loads(pack.limited(qa / "mix.json", 65536))
    if spec.pop("root") != extract.ROOT or pack.digest(pack.canonical(spec)) != extract.ROOT:
        raise ValueError("wrong QA spec")
    if local.file_hash(qa / "extract.u16") != spec["sha256"]:
        raise ValueError("wrong QA overlay")
    data = np.fromfile(qa / "extract.u16", "<u2").reshape(-1, WIDTH)
    targets, _ = bench.recipe(books, None)
    targets[reader.QA] = data.size
    targets[reader.WEB] -= data.size
    _, plan = bench.schedule(targets, gpu.ROWS * gpu.GPUS)
    return data, spec["stages"], targets, plan


def write(args, slots, data):
    total = marked = 0
    checks = []
    parent = "format-wsp" if args.variant in ("editor", "tools") else "format"
    for file in ("mix.json", "heldout.u16", "tokenizer.model"):
        pack.atomic(args.output / file, pack.limited(args.original / file, 1024**2))
    for rank in range(gpu.GPUS):
        ids, valid = gpu.stage_cached(args.original, {"root": gpu.public_root(parent)}, rank, gpu.STEPS)
        step, col = divmod(slots, gpu.ROWS * gpu.GPUS)
        mine = col // gpu.ROWS == rank
        idx = (step[mine], col[mine] % gpu.ROWS)
        if not np.all(valid[idx] == WIDTH):
            raise ValueError("partial row")
        old = ids[idx][:, 1:]
        replacement = data[mine]
        keep = replacement == 65535
        if args.variant in ("science", "contrast", "wsp", "editor", "tools") and (old >= extract.FLAG).any():
            raise ValueError("would replace reading targets")
        replacement[keep] = old[keep]
        ids[idx[0], idx[1], 1:] = replacement
        total += int(valid.sum())
        marked += int(np.count_nonzero(ids[:, :, 1:] >= extract.FLAG))
        path = args.output / f"rank-{rank}.bin"
        with path.open("xb") as f:
            f.write(valid)
            f.write(ids)
        checks.append(local.file_hash(path))
    if total != gpu.BUDGET or marked != 3139581:
        raise ValueError(f"wrong counts: {total} {marked}")
    payload = pack.canonical(checks)
    digest = pack.digest(payload)
    if gpu.PUBLIC_RANKS.get("format-" + args.variant, digest) != digest:
        raise ValueError("rank pin mismatch")
    pack.atomic(args.output / "ranks.json", payload)
    print(args.variant, total, marked, digest, flush=True)


def pair_slots(examples, locations, answers, passages):
    """Match related questions to adjacent, same-length slots within one stage."""
    slots = defaultdict(list)
    for row in locations:
        for a, b in pairwise(row):
            left, right = sorted((a, b), key=lambda i: len(examples[i]))
            slots[len(examples[left]), len(examples[right])].append((left, right))
    assigned, used = {}, set()
    pairs = 0
    for group in passages.values():
        for i, j in combinations(group, 2):
            if i in used or j in used or answers[i] == answers[j]:
                continue
            i, j = sorted((i, j), key=lambda k: len(examples[k]))
            available = slots.get((len(examples[i]), len(examples[j])))
            while available:
                left, right = available.pop()
                if left in assigned or right in assigned:
                    continue
                assigned[left], assigned[right] = i, j
                used.update((i, j))
                pairs += 1
                break
    # Keep unrelated examples in place unless their old slot was assigned.
    displaced = defaultdict(list)
    for i in sorted(assigned.keys() - used):
        displaced[len(examples[i])].append(i)
    for i in sorted(used - assigned.keys()):
        assigned[i] = displaced[len(examples[i])].pop()
    order = [assigned.get(i, i) for i in range(len(examples))]
    if sorted(order) != list(range(len(order))) or any(
            len(examples[i]) != len(examples[j]) for i, j in enumerate(order)):
        raise ValueError("grouping must be a length-preserving permutation")
    return order, pairs


def group_stage(tok, rows, stage):
    examples, locations = [], []
    for row in rows:
        column, indices = 0, []
        for end in np.flatnonzero(row == extract.FLAG + tok.eos_id()) + 1:
            if row[column] != tok.bos_id():
                raise ValueError("unexpected reading example")
            indices.append(len(examples))
            examples.append(row[column:end])
            column = end
        if (row[column:] != 65535).any():
            raise ValueError("unparsed target")
        locations.append(indices)
    if len(examples) != stage["answers"] + stage.get("refusals", 0):
        raise ValueError("example count")
    answers, passages = {}, defaultdict(list)
    for indices in batched(range(len(examples)), 1024):
        texts = tok.decode([(examples[i] % extract.FLAG).tolist() for i in indices])
        for i, text in zip(indices, texts, strict=True):
            passage, _, qa = text.rpartition("Question:")
            question, _, answer = qa.rpartition("Answer:")
            answer = " ".join(prep.words(answer))
            if passage and question and answer and answer != "not stated":
                passages[passage.strip()].append(i)
                answers[i] = answer
    order, count = pair_slots(examples, locations, answers, passages)
    if not count:
        raise ValueError("no matched pairs")
    out = np.full_like(rows, 65535)
    for row, indices in zip(out, locations, strict=True):
        data = np.concatenate([examples[order[i]] for i in indices])
        row[:len(data)] = data
    if not np.array_equal(out == 65535, rows == 65535):
        raise ValueError("changed filler positions")
    print("stage", stage["radius"], "adjacent pairs", count, "of", len(examples), flush=True)
    return out


def build(args):
    import sentencepiece as spm

    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    tok = spm.SentencePieceProcessor(model_proto=pack.limited(args.original / "tokenizer.model", 1024**2))
    if pack.digest(tok.serialized_model_proto()) != mix.load(args.original, mix.MS50_ROOT)["vocab_sha256"]:
        raise ValueError("wrong tokenizer")
    qa, stages, targets, plan = schedule(args.books, args.qa)
    if args.variant == "group":
        slots = np.flatnonzero(plan[0] == sorted(targets).index(reader.QA))
        data = np.empty_like(qa)
        start = 0
        for stage in stages:
            end = start + stage["windows"]
            data[start:end] = group_stage(tok, qa[start:end], stage)
            start = end
        if start != len(qa) or len(slots) != len(qa):
            raise ValueError("incomplete QA schedule")
        write(args, slots, data)
        return
    groups = science(tok, args)
    lengths = (qa != 65535).sum(axis=1)
    _, slots = prep.placements(plan, sorted(targets), lengths, 97744, len(groups), extend=True)
    data = np.full((len(groups), WIDTH), 65535, dtype="<u2")
    for i, group in enumerate(groups):
        ids = np.concatenate(group)
        data[i, :len(ids)] = ids
    if np.count_nonzero(data != 65535) != TARGETS:
        raise ValueError("science budget")
    write(args, slots, data)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=["science", "group"])
    for key in ("original", "books", "qa", "output", "archives", "dev", "arc"):
        parser.add_argument(key, type=Path)
    build(parser.parse_args())
