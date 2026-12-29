# SPDX-License-Identifier: Apache-2.0
"""Progressive SQuAD train-only reading windows for the public MS-50M experiment."""
import argparse
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_reader as reader

from mindseed import local, mix, pack

FLAG = 8192
WIDTH = reader.WIDTH
ROOT = "258799181edf4d23328d2641fb00cfccc230e6672366351636fe04adbc362e20"
GROUNDED_ROOT = "5e77a9f1fdfd728d5a93c0f8bc15c2ec703976c82c11083619b176b5b9abab54"
SPAN_ROOT = "a049345fee5489e2baa36abb4e7460a55b9360bcb7cae17bcc5deb9ee80d5b12"


def excerpt(passage, answer, radius):
    """Include the sentence containing the answer, then add neighboring sentences."""
    pos = passage.index(answer)
    boundaries = [0, *(m.end() for m in re.finditer(r"(?<=[.?!])\s+", passage)), len(passage)]
    left = max(i for i, b in enumerate(boundaries) if b <= pos)
    right = next(i for i, b in enumerate(boundaries) if b >= pos + len(answer))
    return passage[boundaries[max(0, left-radius)]:boundaries[min(len(boundaries)-1, right+radius)]]


def examples(rows, radius, rng, *, grounded=False, span=False):
    for prompt, answers in rows:
        if not answers:
            # Only introduce negatives on full passages; never convert a cropped positive.
            if radius is None and (grounded or rng.random() < (0.5 if span else 0.2)):
                yield prompt, "Not stated.", False
            continue
        answer = answers[0]
        if radius is not None:
            title, _, rest = prompt.partition("] ")
            passage, sep, question = rest.rpartition("\nQuestion: ")
            if not sep or not answer.strip() or answer not in passage:
                continue
            prompt = title + "] " + excerpt(passage, answer, radius).strip() + sep + question
        yield prompt, answer, True


def followups(rows, rng):
    """Practice switching questions without changing the evidence or copying the last answer."""
    groups = {}
    for prompt, answers in rows:
        passage, sep, question = prompt.rpartition("\nQuestion: ")
        if sep and answers and answers[0].strip() and answers[0] in passage:
            groups.setdefault(passage, {})[question] = answers[0]
    for passage, pairs in groups.items():
        turns = list(pairs.items())
        rng.shuffle(turns)
        for i, (question, answer) in enumerate(turns):
            previous = turns[i-1]
            if previous[1].casefold() == answer.casefold():
                continue
            prompt = (passage + "\nQuestion: " + previous[0] + " " + previous[1]
                      + "\nQuestion: " + question)
            yield prompt, answer, True


def encode(tok, batch, counts, *, grounded=False, span=False):
    prompts, answers, positives = zip(*batch, strict=True)
    prefixes = tok.encode(list(prompts), add_bos=True, num_threads=6)
    suffixes = tok.encode(list(answers), add_eos=True, num_threads=6)
    for prefix, suffix, positive in zip(prefixes, suffixes, positives, strict=True):
        if len(prefix) + len(suffix) > WIDTH:
            continue
        ids = np.asarray(prefix + suffix, dtype="<u2")
        # Keep the answer and refusal classes out of the vocabulary. Include EOS.
        ids[len(prefix):] += 2 * FLAG if (grounded or span) and not positive else FLAG
        if span and positive and len(suffix) > 1:
            ids[len(prefix)] += 2 * FLAG  # Class 3: first answer token, never EOS.
        counts["answers" if positive else "refusals"] += 1
        counts["weighted_tokens"] += len(suffix)
        counts["qa_tokens"] += len(ids)
        yield ids


def prepare(base, train, output, *, grounded=False, span=False):
    import sentencepiece as spm

    parent = mix.load(base, mix.MS50_ROOT)
    tok = spm.SentencePieceProcessor(model_proto=mix.verify(base, parent))
    if len(tok) != FLAG:
        raise ValueError("wrong vocabulary")
    docs = list(reader.questions(train))
    rng = random.Random(42)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    overlay = output / "extract.u16"
    stages = []
    with overlay.open("xb") as stream:
        stages_in_order = (0, 1, "followup", None, None, None) if span else (0, 1, None, None, None)
        for radius in stages_in_order:
            counts = Counter()
            batches = list(followups(docs, rng) if radius == "followup" else
                           examples(docs, radius, rng, grounded=grounded, span=span))
            rng.shuffle(batches)
            encoded = (ids for i in range(0, len(batches), 512)
                       for ids in encode(tok, batches[i:i+512], counts, grounded=grounded, span=span))
            windows = reader.group(encoded)
            for group in windows:
                # Fill any residual space with the original web stream at assembly time.
                row = np.full(WIDTH, 65535, dtype="<u2")
                packed = np.concatenate(group)
                row[:len(packed)] = packed
                stream.write(row)
            stages.append({"radius": radius, "windows": len(windows), **counts})
    spec = {"format": "mindseed/extract-v1", "squad_train": reader.TRAIN,
            "base": parent["root"], "sha256": local.file_hash(overlay), "stages": stages}
    if grounded:
        spec["format"] = "mindseed/grounded-v1"
    if span:
        spec["format"] = "mindseed/span-v1"
    spec["root"] = pack.digest(pack.canonical(spec))
    pack.atomic(output / "mix.json", pack.canonical(spec))
    return spec


def batches(base, textbooks, overlay, rows, *, grounded=False, span=False, early=False):
    from types import SimpleNamespace

    import bench_reader as bench

    spec = json.loads(pack.limited(overlay / "mix.json", 65536))
    path = overlay / "extract.u16"
    expected = SPAN_ROOT if span else GROUNDED_ROOT if grounded else ROOT
    if (spec.pop("root") != expected or pack.digest(pack.canonical(spec)) != expected
            or path.is_symlink() or local.file_hash(path) != spec["sha256"]):
        raise ValueError("wrong Extract overlay")
    targets, _ = bench.recipe(textbooks, None)
    size = sum(s["windows"] for s in spec["stages"]) * WIDTH
    targets[reader.WEB] -= size
    streams = bench.open_streams(SimpleNamespace(base=base, textbooks=textbooks, overlay=None), targets)
    # Use consecutive, disjoint web tokens for the gaps, never another QA target.
    raw = np.fromfile(path, dtype="<u2")
    gap = raw == 65535
    start = targets[reader.WEB]
    web = np.memmap(base / (reader.WEB + ".u16"), dtype="<u2", mode="r")
    raw[gap] = web[start+1:start+1+gap.sum()]
    limit = (4 if span else 3 if grounded else 2) * FLAG
    if span and (raw >= 3 * FLAG).sum() != sum(s["answers"] for s in spec["stages"]):
        raise ValueError("expected one answer start per positive")
    if len(raw) != size or raw.max() >= limit or (raw >= FLAG).sum() != sum(
            s["weighted_tokens"] for s in spec["stages"]):
        raise ValueError("incorrect training mask")
    targets[reader.QA] = size
    streams[reader.QA] = np.concatenate((web[start:start+1], raw % FLAG))
    if early and not span:
        raise ValueError("the early schedule is for Span only")
    _, plan = bench.schedule(targets, rows, halfway=early)
    # Preserve the order of the short-to-full curriculum across the late QA slots.
    selected = plan[0] == sorted(targets).index(reader.QA)
    plan[1][selected] = np.arange(0, size, WIDTH)
    ids, counts = bench.partition(plan, streams, 0, 1)
    ids[:, :, 1:][selected] = raw.reshape(-1, WIDTH)
    return ids, counts


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("train", type=Path)
    parser.add_argument("output", type=Path)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--grounded", action="store_true", help="keep all full-passage negatives")
    variant.add_argument("--span", action="store_true", help="practice follow-ups and mark answer starts")
    args = parser.parse_args()
    print(json.dumps(prepare(args.base, args.train, args.output, grounded=args.grounded,
                             span=args.span), indent=2))
