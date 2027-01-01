# SPDX-License-Identifier: Apache-2.0
"""Check exact in-window test-question overlap, not paraphrases or sources."""

import argparse
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from score_science import SPLITS, gpu, pack, read_split


def science_probes(folder):
    for name in SPLITS:
        for i, row in enumerate(read_split(folder, name)):
            yield name, i, row["question"] if name == "sciq" else row["question_stem"]


def seven_probes(folder):
    from score_seven import TASKS, dataset, example

    for name in TASKS:
        for i, row in enumerate(dataset(folder, name)):
            if name.startswith("race-"):
                yield name + "-article", i, row["article"]
                text = row["question"]
            elif name == "lambada":
                text = row["text"]
            elif name == "arc-easy":
                text = row["question"]
            elif name == "hellaswag":
                text = row["ctx"]
            else:
                text = example(name, row)[0]
            yield name, i, text


def reasoning_probes(folder):
    from score_seven import dataset, example, reasoning

    for name in reasoning.TASKS:
        for i, row in enumerate(dataset(folder, name)):
            stem = example(name, row)[0].removesuffix("\nAnswer:")
            yield name, i, stem


def matches(folder, ranks, recipe, *, seven=False, reasoning=False):
    import ahocorasick
    import sentencepiece as sp
    from train_wsp50 import TOKENIZER

    vocab = pack.limited(ranks / "tokenizer.model", 2**20)
    if pack.digest(vocab) != TOKENIZER:
        raise ValueError("unexpected tokenizer")
    tok = sp.SentencePieceProcessor(model_proto=vocab)
    probes = defaultdict(list)
    hits = {}
    source = reasoning_probes if reasoning else seven_probes if seven else science_probes
    for name, i, text in source(folder):
        ids = tok.encode(text)
        if not ids or max(ids) >= gpu.VOCAB:
            raise ValueError("invalid query")
        # A short generic stem like "Why?" is not evidence of contamination.
        # For long contexts, look for partial copies at three fixed offsets.
        if seven and len(ids) < 13:
            name += "-short"
        key = "".join(map(chr, ids))
        hits.setdefault(name, set())
        if (seven or reasoning) and len(key) > 32:
            for start in {0, (len(key) - 32) // 2, len(key) - 32}:
                probes[key[start : start + 32]].append((name, i))
        else:
            probes[key].append((name, i))
    trie = ahocorasick.Automaton()
    for key, refs in probes.items():
        trie.add_word(key, refs)
    trie.make_automaton()
    total = 0
    for i in range(gpu.GPUS):
        batch, valid = gpu.stage_cached(ranks, {"root": gpu.public_root(recipe)}, i, gpu.STEPS)
        total += int(valid.sum())
        # Map each target ID to one code point; use an impossible ID at
        # the start of each row to avoid cross-window or padding matches.
        for j in range(0, gpu.STEPS, 128):
            data = batch[j : j + 128] % gpu.VOCAB
            data[:, :, 0] = gpu.VOCAB
            if np.min(valid[j : j + 128]) < gpu.LENGTH:
                data[:, :, 1:][np.arange(gpu.LENGTH) >= valid[j : j + 128, :, None]] = gpu.VOCAB
            for _, refs in trie.iter(data.astype("<u2", copy=False).tobytes().decode("utf-16-le")):
                for name, index in refs:
                    hits[name].add(index)
        del batch
        print(recipe, i, {k: len(v) for k, v in hits.items()}, flush=True)
    if total != gpu.BUDGET:
        raise ValueError("wrong token count")
    return {k: sorted(v) for k, v in hits.items()}


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("ranks", type=Path)
    p.add_argument("output", type=Path)
    suite = p.add_mutually_exclusive_group()
    suite.add_argument("--seven", action="store_true")
    suite.add_argument("--reasoning", action="store_true")
    args = p.parse_args()
    report = matches(
        args.folder, args.ranks, args.ranks.name, seven=args.seven, reasoning=args.reasoning
    )
    with args.output.open("xb") as f:
        f.write(pack.canonical(report))
