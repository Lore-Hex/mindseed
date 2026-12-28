# SPDX-License-Identifier: Apache-2.0
"""Build an owner-local SQuAD 2.0 overlay for the original Education 1B mix."""
import argparse
import bisect
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mindseed import local, mix, pack

WEB = "fineweb-edu-dedup"
QA = "squad2"
WIDTH = 1024
# Stanford SQuAD 2.0; see tensorflow_datasets/datasets/squad/checksums.tsv.
TRAIN = "68dcfbb971bd3e96d5b46c7177b16c1a4e7d4bdef19fb204502738552dede002"
DEV = "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8"
READER_ROOT = "adc1641501dd5aa36babf1b4775326f7ba4527bc12731518636b6425e1826cbf"


def verify(folder):
    spec = json.loads(pack.limited(folder / "mix.json", 65536))
    root = spec.pop("root")
    path = folder / f"{QA}.u16"
    if (root != READER_ROOT or pack.digest(pack.canonical(spec)) != root
            or spec["base"] != mix.MS50_ROOT or spec["squad_train"] != TRAIN
            or sum(spec["targets"].values()) != 10**9 or path.is_symlink()
            or path.stat().st_size != 2 * (spec["targets"][QA] + 1)
            or local.file_hash(path) != spec["sha256"]):
        raise ValueError("wrong Reader overlay")
    return spec["targets"]


def questions(path, *, dev=False):
    data = pack.limited(path, 45_000_000)
    if pack.digest(data) != (DEV if dev else TRAIN):
        raise ValueError("wrong SQuAD split or digest")
    for article in json.loads(data)["data"]:
        title = article["title"].replace("_", " ")
        for paragraph in article["paragraphs"]:
            context = paragraph["context"]
            for qa in paragraph["qas"]:
                answers = [item["text"] for item in qa["answers"]]
                if qa["is_impossible"] != (not answers):
                    raise ValueError("inconsistent SQuAD label")
                yield f"[{title}] {context}\nQuestion: {qa['question']}\nAnswer:", answers


def encode(path, tok):
    # Keep question, passage and target intact. Never truncate away a negative example.
    counts, examples, docs = Counter(), [], []
    for prompt, answers in questions(path):
        docs.append((prompt + " " + (answers[0] if answers else "Not stated."), bool(answers)))
    for start in range(0, len(docs), 512):
        batch = docs[start:start+512]
        ids = tok.encode([text for text, _ in batch], add_bos=True, add_eos=True,
                         num_threads=6, return_type="numpy")
        for item, (_, answerable) in zip(ids, batch, strict=True):
            counts["total"] += 1
            for length in (256, 512, WIDTH):
                counts[f"fits_{length}"] += len(item) <= length
            if len(item) <= WIDTH:
                examples.append(item.astype("<u2"))
                counts["answerable" if answerable else "unanswerable"] += 1
                counts["qa_tokens"] += len(item)
    return examples, dict(counts)


def group(examples, width=WIDTH):
    """Best fit decreasing. Never split an example or reuse a training question."""
    buckets, rows, available = {}, [], []
    for ids in sorted(examples, key=len, reverse=True):
        if not 0 < len(ids) <= width:
            raise ValueError("record cannot fit in a window")
        pos = bisect.bisect_left(available, len(ids))
        if pos == len(available):
            room, row = width, []
            rows.append(row)
        else:
            room = available[pos]
            row = buckets[room].pop()
            if not buckets[room]:
                available.pop(pos)
        row.append(ids)
        room -= len(ids)
        if room:
            if not buckets.get(room):
                bisect.insort(available, room)
            buckets.setdefault(room, []).append(row)
    random.Random(42).shuffle(rows)
    return rows


def prepare(base, path, output):
    import sentencepiece as spm

    parent = mix.load(base, mix.MS50_ROOT)
    tok = spm.SentencePieceProcessor(model_proto=mix.verify(base, parent))
    examples, counts = encode(path, tok)
    rows = group(examples)
    size = WIDTH * len(rows)
    targets = {**mix.TARGETS, WEB: mix.TARGETS[WEB] - size, QA: size}
    if not 0 < size < 300_000_000:
        raise ValueError("invalid reading overlay size")
    # Retain remaining web labels exactly once; fill gaps after complete QA examples.
    web = np.memmap(base / f"{WEB}.u16", dtype="<u2", mode="r")
    start = targets[WEB]
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    overlay = output / f"{QA}.u16"
    with overlay.open("xb") as stream:
        stream.write(web[start:start+1])
        for row in rows:
            docs = np.concatenate(row)
            stream.write(docs)
            gap = WIDTH - len(docs)
            stream.write(web[start+1:start+1+gap])
            start += gap
    if start + counts["qa_tokens"] != mix.TARGETS[WEB]:
        raise ValueError("incorrect replacement count")
    spec = {"base": parent["root"], "squad_train": TRAIN, "targets": targets,
            "counts": counts, "sha256": local.file_hash(overlay)}
    spec["root"] = pack.digest(pack.canonical(spec))
    pack.atomic(output / "mix.json", pack.canonical(spec))
    verify(output)
    return spec


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("train_json", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    print(json.dumps(prepare(args.base, args.train_json, args.output), indent=2))
